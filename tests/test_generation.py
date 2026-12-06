import json

import pytest
from pypdf import PdfReader

from exercisemaker.exercise_maker import ExerciseGenerationService
from exercisemaker.gemini_client import GeminiResponseError, exercise_schema, parse_exercises
from exercisemaker.pdf_writer import PDFWriter
from exercisemaker.promp_builder import Check, Exercise, ExerciseSet, GenerationConfig, PromptBuilder
from exercisemaker.verifier import NOT_APPLICABLE, OK, WRONG, Verifier

CONFIG = GenerationConfig(liczba_zadan=2, poziom="liceum", temat="Funkcja kwadratowa")


def exercise(answer: str, expected: list[str], question: str = "Rozwiąż x² + x − 6 = 0.") -> Exercise:
    return Exercise(
        exercise_type="umiejetnosciowe", question=question, points=2, answer=answer,
        solution_steps=["Δ = 1 + 24 = 25", f"Odpowiedź: {answer}"], source="books/a.pdf, strona 1",
        checks=[Check("rownanie", "x**2 + x - 6 = 0", "x", expected)],
    )


def theory() -> Exercise:
    return Exercise("pamieciowe", "Podaj wzór na Δ.", 1, "Δ = b² − 4ac", ["Δ = b² − 4ac"], "")


class FakeRetriever:
    def retrieve(self, vector_store, query):
        return ["fragment"]

    def format_documents(self, documents):
        return "materiał"

    def collect_images(self, documents):
        return []


class ScriptedLLM:
    """Zwraca kolejne odpowiedzi z listy i zapamiętuje prompty."""

    def __init__(self, *responses):
        self.responses = list(responses)
        self.prompts = []

    def generate(self, prompt, count, images=None):
        self.prompts.append(prompt)
        response = self.responses.pop(0)
        if isinstance(response, Exception):
            raise response
        return response


@pytest.fixture(scope="module")
def verifier():
    with Verifier() as v:
        yield v


def test_schema_forces_exact_count_and_checks():
    schema = exercise_schema(3)
    exercises = schema.properties["exercises"]
    assert (exercises.min_items, exercises.max_items) == (3, 3)
    assert "checks" in exercises.items.required


def test_parse_exercises_reads_checks_and_strips_step_numbers():
    payload = {"exercises": [{
        "exercise_type": "umiejetnosciowe", "question": "q", "points": 2, "answer": "a",
        "solution_steps": ["Krok 1: liczymy", "Krok 2. wynik"], "source": "s",
        "checks": [{"kind": "wartosc", "expression": "2+2", "variable": "", "expected": ["4"]}],
    }]}
    parsed = parse_exercises(json.dumps(payload)).exercises[0]
    assert parsed.solution_steps == ["liczymy", "wynik"]
    assert parsed.checks == [Check("wartosc", "2+2", "", ["4"])]


@pytest.mark.parametrize("text", ["nie json", '{"exercises": [{"exercise_type": "zly"}]}',
                                  '{"exercises": [{"checks": [1]}]}'])
def test_parse_exercises_rejects_bad_json(text):
    with pytest.raises(GeminiResponseError):
        parse_exercises(text)


def test_wrong_exercise_is_sent_back_and_repaired(verifier):
    llm = ScriptedLLM(
        ExerciseSet([exercise("x = 3", ["3"]), theory()]),         # pierwsza odpowiedź: błąd
        ExerciseSet([exercise("x = 2 lub x = −3", ["2", "-3"])]),  # poprawka tylko błędnego
    )
    service = ExerciseGenerationService(FakeRetriever(), PromptBuilder(), llm, verifier=verifier)
    result = service.generate(None, CONFIG)

    assert [e.verification for e in result.exercises] == [OK, NOT_APPLICABLE]
    assert result.exercises[0].answer == "x = 2 lub x = −3"
    repair_prompt = llm.prompts[1]
    assert "blad_weryfikacji" in repair_prompt and "{-3, 2}" in repair_prompt
    assert "Podaj wzór na Δ" not in repair_prompt  # poprawne zadania nie wracają do modelu


def test_exercise_still_wrong_after_repairs_is_flagged(verifier):
    wrong = exercise("x = 3", ["3"])
    llm = ScriptedLLM(ExerciseSet([wrong, theory()]), ExerciseSet([exercise("x = 4", ["4"])]),
                      ExerciseSet([exercise("x = 5", ["5"])]))
    service = ExerciseGenerationService(FakeRetriever(), PromptBuilder(), llm, verifier=verifier)
    result = service.generate(None, CONFIG)

    assert result.exercises[0].verification == WRONG
    assert len(llm.prompts) == 3  # generowanie + 2 rundy poprawek


def test_failed_repair_keeps_original_set(verifier):
    llm = ScriptedLLM(ExerciseSet([exercise("x = 3", ["3"]), theory()]),
                      *[GeminiResponseError("pusta odpowiedź")] * 3)
    service = ExerciseGenerationService(FakeRetriever(), PromptBuilder(), llm, verifier=verifier)
    result = service.generate(None, CONFIG)

    assert result.exercises[0].verification == WRONG
    assert len(result.exercises) == 2


def test_without_verifier_nothing_is_checked():
    llm = ScriptedLLM(ExerciseSet([exercise("x = 3", ["3"]), theory()]))
    result = ExerciseGenerationService(FakeRetriever(), PromptBuilder(), llm).generate(None, CONFIG)
    assert {e.verification for e in result.exercises} == {"nie_sprawdzano"}


def test_answer_key_shows_verification_but_student_sheet_does_not(tmp_path, verifier):
    good, bad = exercise("x = 2 lub x = −3", ["2", "-3"]), exercise("x = 3", ["3"])
    exercise_set = ExerciseSet([good, bad, theory()])
    verifier.verify_set(exercise_set)

    writer = PDFWriter()
    writer.save_exercises(exercise_set, tmp_path / "zadania.pdf", "Test")
    writer.save_answer_key(exercise_set, tmp_path / "klucz.pdf", "Test")

    def text(name):
        return "\n".join(page.extract_text() for page in PdfReader(tmp_path / name).pages)

    key = text("klucz.pdf")
    assert "✓ Wynik sprawdzony automatycznie (SymPy)" in key
    assert "Weryfikacja wykazała niezgodność" in key
    assert "Sprawdzone w SymPy: 1" in key and "Do ręcznej kontroli: 1" in key
    sheet = text("zadania.pdf")
    assert "SymPy" not in sheet and "x = 3" not in sheet
