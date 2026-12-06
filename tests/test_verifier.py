import pytest

from exercisemaker.promp_builder import Check, Exercise
from exercisemaker.verifier import (
    NOT_APPLICABLE, OK, UNVERIFIED, WRONG, UnsafeExpression, Verifier, evaluate_check, normalize,
    summarize, validate,
)


@pytest.mark.parametrize(
    ("kind", "expression", "variable", "expected"),
    [
        ("rownanie", "x**2 + x - 6 = 0", "x", ("2", "-3")),
        ("rownanie", "x² + x − 6 = 0", "x", ("-3", "2")),          # zapis Unicode od modelu
        ("rownanie", "x**2 + x - 6", "x", ("x₁ = 2", "x₂ = −3")),  # bez "= 0", wynik z nazwą
        ("rownanie", "36 - 4*k = 0", "k", ("9",)),                  # parametr
        ("rownanie", "x**2 - 6*x + 9 = 0", "", ("3",)),             # niewiadoma wykryta sama
        ("wartosc", "-2*3**2 + 12*3 + 14", "", ("32",)),
        ("wartosc", "-3/4*(1 + 1)*(1 - 5)", "", ("6",)),
        ("wartosc", "√8", "", ("2√2",)),
        ("wartosc", "0.5 + 1/4", "", ("3/4",)),
        ("wartosc", "sin(pi/6)", "", ("1/2",)),
        ("tozsamosc", "x**2 - 4x - 5", "", ("(x + 1)(x - 5)",)),
    ],
)
def test_correct_answers_are_verified(kind, expression, variable, expected):
    assert evaluate_check(kind, expression, variable, expected) == (OK, "")


@pytest.mark.parametrize(
    ("kind", "expression", "variable", "expected"),
    [
        ("rownanie", "x**2 + x - 6 = 0", "x", ("3",)),        # zły pierwiastek
        ("rownanie", "x**2 + x - 6 = 0", "x", ("2",)),        # brakuje jednego pierwiastka
        ("rownanie", "x - 1 = 0", "x", ("1", "5")),            # nadmiarowy pierwiastek
        ("wartosc", "-2*3**2 + 12*3 + 14", "", ("30",)),
        ("tozsamosc", "x**2 - 4x - 5", "", ("(x + 1)(x + 5)",)),
    ],
)
def test_wrong_answers_are_flagged(kind, expression, variable, expected):
    status, note = evaluate_check(kind, expression, variable, expected)
    assert status == WRONG
    assert note.startswith("SymPy")


@pytest.mark.parametrize(
    ("kind", "expression", "variable", "expected"),
    [
        ("rownanie", "sin(x) = 0", "x", ("0",)),           # nieskończenie wiele rozwiązań
        ("rownanie", "x + y = 1", "x", ("1",)),            # dwie niewiadome
        ("wartosc", "2 +* 3", "", ("5",)),                 # błąd składni
        ("wartosc", "2", "", ()),                          # brak wyniku
        ("nieznany", "2", "", ("2",)),
        ("wartosc", "xy + 1", "", ("1",)),                 # wieloliterowa nazwa
    ],
)
def test_unverifiable_checks_are_not_reported_as_wrong(kind, expression, variable, expected):
    status, _ = evaluate_check(kind, expression, variable, expected)
    assert status == UNVERIFIED


@pytest.mark.parametrize(
    "payload",
    [
        "__import__('os').system('ls')",
        "__import__(os)",
        "exec(1)",
        "eval(x)",
        "x.__class__",
        "lambda: 1",
        "open(x)",
        "1" * 400,
    ],
)
def test_code_injection_is_rejected_before_parsing(payload):
    with pytest.raises(UnsafeExpression):
        validate(payload)
    status, note = evaluate_check("wartosc", payload, "", ("0",))
    assert status == UNVERIFIED
    assert "odrzucono" in note


def test_normalize_school_notation():
    assert normalize("x² − 2·x") == "x**(2) - 2*x"
    assert normalize("x⁻¹") == "x**(-1)"
    assert normalize("√2 + √(x + 1)") == "sqrt(2) + sqrt(x + 1)"
    assert normalize("x₁ · π") == "x1 * pi"


def test_summarize():
    assert summarize([]) == (NOT_APPLICABLE, "")
    assert summarize([(OK, ""), (OK, "")]) == (OK, "")
    assert summarize([(OK, ""), (UNVERIFIED, "a")]) == (UNVERIFIED, "a")
    assert summarize([(UNVERIFIED, "a"), (WRONG, "b")]) == (WRONG, "b")


def _exercise(*checks: Check) -> Exercise:
    return Exercise("umiejetnosciowe", "Rozwiąż x² + x − 6 = 0.", 2, "x = 2 lub x = −3",
                    ["Δ = 25"], "", checks=list(checks))


def test_verifier_runs_checks_in_worker_process():
    good = Check("rownanie", "x**2 + x - 6 = 0", "x", ["2", "-3"])
    bad = Check("wartosc", "2 + 2", "", ["5"])
    with Verifier() as verifier:
        ok, wrong, empty = _exercise(good), _exercise(good, bad), _exercise()
        for exercise in (ok, wrong, empty):
            verifier.verify(exercise)
    assert ok.verification == OK
    assert wrong.verification == WRONG and "2 + 2" in wrong.verification_note
    assert empty.verification == NOT_APPLICABLE


def test_verifier_timeout_marks_unverified_and_recovers():
    check = Check("wartosc", "2 + 2", "", ["4"])
    with Verifier(timeout=0.001) as verifier:
        # Start procesu roboczego trwa dłużej niż 1 ms -> limit czasu.
        assert verifier.run_check(check)[0] == UNVERIFIED
        verifier.timeout = 30
        assert verifier.run_check(check) == (OK, "")
