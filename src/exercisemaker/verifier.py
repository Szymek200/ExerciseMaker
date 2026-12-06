"""Weryfikacja odpowiedzi Gemini w SymPy.

Wyrażenia pochodzą od modelu, więc są niezaufane: parse_expr wewnętrznie używa eval.
Dlatego przed parsowaniem dopuszczamy tylko określone znaki i nazwy, a obliczenia
wykonujemy w osobnym procesie z limitem czasu (solve potrafi się zawiesić).
"""
from __future__ import annotations

import logging
import multiprocessing
import re
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from exercisemaker.promp_builder import Check, Exercise, ExerciseSet

logger = logging.getLogger(__name__)

# Statusy zadania (pole Exercise.verification)
OK = "zweryfikowane"
WRONG = "blad"
UNVERIFIED = "niezweryfikowane"
NOT_APPLICABLE = "nie_dotyczy"

CHECK_KINDS = ("rownanie", "wartosc", "tozsamosc")
MAX_LENGTH = 300

_UNICODE = {
    "−": "-", "–": "-", "—": "-", "·": "*", "×": "*", "÷": "/", "π": "pi", "∞": "oo",
    "₀": "0", "₁": "1", "₂": "2", "₃": "3", "₄": "4", "₅": "5", "₆": "6", "₇": "7", "₈": "8", "₉": "9",
}
_SUPERSCRIPT = str.maketrans("⁻⁰¹²³⁴⁵⁶⁷⁸⁹", "-0123456789")
_ALLOWED_CHARS = re.compile(r"^[0-9A-Za-z_+\-*/^().,\s=]*$")
_IDENTIFIER = re.compile(r"[A-Za-z_][A-Za-z_0-9]*")
_SYMBOL_NAME = re.compile(r"[A-Za-z](_?\d+)?")
_FUNCTION_NAMES = {
    "sqrt", "root", "sin", "cos", "tan", "cot", "asin", "acos", "atan",
    "log", "ln", "exp", "Abs", "abs", "factorial", "binomial", "pi", "E", "oo",
}


class UnsafeExpression(ValueError):
    """Wyrażenie odrzucone przed parsowaniem."""


def normalize(text: str) -> str:
    """Zamienia zapis „szkolny” od modelu na składnię SymPy: x² → x**2, 3·x → 3*x, √2 → sqrt(2)."""
    text = str(text).strip()
    for old, new in _UNICODE.items():
        text = text.replace(old, new)
    text = re.sub(r"[⁻⁰¹²³⁴⁵⁶⁷⁸⁹]+", lambda m: f"**({m.group().translate(_SUPERSCRIPT)})", text)
    text = text.replace("√(", "sqrt(")
    text = re.sub(r"√(\d+(?:\.\d+)?|[A-Za-z])", r"sqrt(\1)", text)
    return text


def validate(text: str) -> str:
    """Zwraca znormalizowane wyrażenie albo rzuca UnsafeExpression."""
    text = normalize(text)
    if not text:
        raise UnsafeExpression("puste wyrażenie")
    if len(text) > MAX_LENGTH:
        raise UnsafeExpression(f"wyrażenie dłuższe niż {MAX_LENGTH} znaków")
    if not _ALLOWED_CHARS.match(text):
        raise UnsafeExpression(f"niedozwolone znaki w {text!r}")
    for name in _IDENTIFIER.findall(text):
        if name not in _FUNCTION_NAMES and not _SYMBOL_NAME.fullmatch(name):
            raise UnsafeExpression(
                f"niedozwolona nazwa {name!r} (zmienne: jedna litera, np. x, a1; mnożenie zapisuj przez *)"
            )
    return text


def _parse(text: str):
    import sympy
    from sympy.parsing.sympy_parser import (
        convert_xor, implicit_multiplication, parse_expr, rationalize, standard_transformations,
    )

    text = validate(text)
    if "=" in text:
        raise UnsafeExpression(f"nieoczekiwany znak '=' w {text!r}")
    local_dict = {
        "sqrt": sympy.sqrt, "root": sympy.root, "sin": sympy.sin, "cos": sympy.cos, "tan": sympy.tan,
        "cot": sympy.cot, "asin": sympy.asin, "acos": sympy.acos, "atan": sympy.atan,
        "log": sympy.log, "ln": sympy.log, "exp": sympy.exp, "Abs": sympy.Abs, "abs": sympy.Abs,
        "factorial": sympy.factorial, "binomial": sympy.binomial,
        "pi": sympy.pi, "E": sympy.E, "oo": sympy.oo,
    }
    # Bez builtins: generowany kod może wołać tylko te konstruktory.
    global_dict = {
        "__builtins__": {}, "Integer": sympy.Integer, "Float": sympy.Float,
        "Rational": sympy.Rational, "Symbol": sympy.Symbol, "Function": sympy.Function,
    }
    transformations = standard_transformations + (implicit_multiplication, convert_xor, rationalize)
    return parse_expr(text, local_dict=local_dict, global_dict=global_dict, transformations=transformations)


def _rhs(text: str) -> str:
    """'x1 = 2' → '2' (model często podaje wynik razem z nazwą)."""
    return text.split("=")[-1] if "=" in text else text


def _equal(a, b) -> bool:
    import sympy

    diff = sympy.simplify(a - b)
    if diff == 0:
        return True
    if diff.free_symbols:
        return sympy.simplify(sympy.expand(diff)) == 0
    try:
        return abs(complex(sympy.N(diff))) < 1e-9
    except (TypeError, ValueError):
        return False


def _fmt(values) -> str:
    return "{" + ", ".join(str(v) for v in values) + "}"


def evaluate_check(kind: str, expression: str, variable: str, expected: tuple[str, ...]) -> tuple[str, str]:
    """Sprawdza jedno wyrażenie. Zwraca (status, opis). Uruchamiane w procesie roboczym."""
    import sympy

    try:
        if not expected:
            return UNVERIFIED, "brak oczekiwanego wyniku"

        if kind == "wartosc":
            value = _parse(expression)
            target = _parse(_rhs(expected[0]))
            if _equal(value, target):
                return OK, ""
            return WRONG, f"SymPy: {expression} = {sympy.nsimplify(sympy.simplify(value))}, a w kluczu {expected[0]}"

        if kind == "tozsamosc":
            left = _parse(expression)
            right = _parse(_rhs(expected[0]))
            if _equal(left, right):
                return OK, ""
            return WRONG, f"SymPy: {expression} ≠ {expected[0]}"

        if kind == "rownanie":
            normalized = validate(expression)
            if normalized.count("=") > 1:
                raise UnsafeExpression("równanie może mieć tylko jeden znak '='")
            if "=" in normalized:
                lhs, rhs = normalized.split("=")
                equation = _parse(lhs) - _parse(rhs)
            else:
                equation = _parse(normalized)

            symbols = equation.free_symbols
            if variable:
                unknown = sympy.Symbol(validate(variable))
            elif len(symbols) == 1:
                unknown = next(iter(symbols))
            else:
                return UNVERIFIED, "nie podano niewiadomej"
            if symbols != {unknown}:
                return UNVERIFIED, f"równanie musi mieć jedną niewiadomą ({unknown}), a ma: {_fmt(symbols)}"

            solutions = sympy.solveset(equation, unknown, domain=sympy.S.Reals)
            if not isinstance(solutions, sympy.FiniteSet):
                return UNVERIFIED, f"zbiór rozwiązań nie jest skończony: {solutions}"

            targets = [_parse(_rhs(value)) for value in expected]
            matched = all(any(_equal(sol, target) for target in targets) for sol in solutions)
            covered = all(any(_equal(sol, target) for sol in solutions) for target in targets)
            if matched and covered:
                return OK, ""
            return WRONG, f"SymPy: rozwiązania {expression} to {_fmt(solutions)}, a w kluczu {_fmt(expected)}"

        return UNVERIFIED, f"nieznany rodzaj sprawdzenia: {kind}"

    except UnsafeExpression as exc:
        return UNVERIFIED, f"odrzucono wyrażenie: {exc}"
    except (SyntaxError, TypeError, ValueError, AttributeError, NotImplementedError, ZeroDivisionError) as exc:
        return UNVERIFIED, f"nie udało się obliczyć: {type(exc).__name__}: {exc}"


def summarize(results: list[tuple[str, str]]) -> tuple[str, str]:
    """Łączy wyniki sprawdzeń jednego zadania w jeden status."""
    if not results:
        return NOT_APPLICABLE, ""
    wrong = [note for status, note in results if status == WRONG]
    if wrong:
        return WRONG, "; ".join(wrong)
    unverified = [note for status, note in results if status == UNVERIFIED]
    if unverified:
        return UNVERIFIED, "; ".join(unverified)
    return OK, ""


class Verifier:
    """Sprawdza zadania w osobnym procesie (limit czasu na każde wyrażenie)."""

    def __init__(self, timeout: float = 5.0):
        self.timeout = timeout
        self._pool = None

    def __enter__(self) -> "Verifier":
        return self

    def __exit__(self, *exc) -> None:
        self.close()

    def close(self) -> None:
        if self._pool is not None:
            self._pool.terminate()
            self._pool.join()
            self._pool = None

    def _get_pool(self):
        if self._pool is None:
            # spawn: proces roboczy nie dziedziczy CUDA ani wątków tokenizera.
            self._pool = multiprocessing.get_context("spawn").Pool(processes=1)
        return self._pool

    def run_check(self, check: "Check") -> tuple[str, str]:
        args = (check.kind, check.expression, check.variable, tuple(check.expected))
        pending = self._get_pool().apply_async(evaluate_check, args)
        try:
            return pending.get(self.timeout)
        except multiprocessing.TimeoutError:
            # Zawieszonego obliczenia nie da się przerwać inaczej niż zabijając proces.
            self.close()
            return UNVERIFIED, f"przekroczono limit czasu {self.timeout:.0f} s dla {check.expression}"

    def verify(self, exercise: "Exercise") -> None:
        results = [self.run_check(check) for check in exercise.checks]
        exercise.verification, exercise.verification_note = summarize(results)

    def verify_set(self, exercise_set: "ExerciseSet") -> None:
        for exercise in exercise_set.exercises:
            self.verify(exercise)
