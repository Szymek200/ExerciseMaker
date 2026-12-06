import logging
from collections import Counter

from exercisemaker.gemini_client import GeminiResponseError
from exercisemaker.promp_builder import GenerationConfig, ExerciseSet
from exercisemaker.verifier import NOT_APPLICABLE, OK, UNVERIFIED, WRONG
from langchain_core.vectorstores import InMemoryVectorStore


logger = logging.getLogger(__name__)


class ExerciseGenerationService:
    """koordynuje proces tworzenia zadan"""
    def __init__(self, material_retriever, prompt_builder, llm_client, max_attempts: int = 3,
                 verifier=None, max_repair_rounds: int = 2):
        self.material_retriever = material_retriever
        self.prompt_builder = prompt_builder
        self.llm_client = llm_client
        self.max_attempts = max_attempts
        self.verifier = verifier
        self.max_repair_rounds = max_repair_rounds

    def _ask(self, prompt: str, count: int, images=None) -> ExerciseSet:
        """Wywołanie modelu z ponawianiem przy niepoprawnej odpowiedzi."""
        for attempt in range(1, self.max_attempts + 1):
            try:
                exercises = self.llm_client.generate(prompt, count=count, images=images or [])
                if len(exercises.exercises) != count:
                    raise GeminiResponseError(
                        f"Gemini zwrócił {len(exercises.exercises)} zadań zamiast {count}"
                    )
                return exercises
            except GeminiResponseError as exc:
                if attempt == self.max_attempts:
                    raise
                logger.warning("Próba %d/%d nieudana: %s. Ponawiam.", attempt, self.max_attempts, exc)

        raise AssertionError("unreachable")

    def generate(self, vector_store: InMemoryVectorStore, config: GenerationConfig) -> ExerciseSet:

        if config.liczba_zadan < 1:
            raise ValueError("Liczba zadań musi być dodatnia.")

        documents = self.material_retriever.retrieve(vector_store=vector_store, query=config.temat)
        if not documents:
            raise ValueError("Nie znaleziono materiałów.")

        materials = self.material_retriever.format_documents(documents)
        images = self.material_retriever.collect_images(documents) if config.include_images else []

        print(f"Materiały: {len(documents)} fragmentów, {len(materials)} znaków, {len(images)} obrazów.")

        prompt = self.prompt_builder.build(materials, config)
        exercises = self._ask(prompt, config.liczba_zadan, images)

        if self.verifier is not None:
            self._verify_and_repair(exercises, config)
        return exercises

    def _verify_and_repair(self, exercise_set: ExerciseSet, config: GenerationConfig) -> None:
        """Sprawdza zadania w SymPy; błędne odsyła do poprawy (tylko je, nie cały zestaw)."""
        exercises = exercise_set.exercises
        self.verifier.verify_set(exercise_set)

        for round_no in range(1, self.max_repair_rounds + 1):
            failed = [i for i, exercise in enumerate(exercises) if exercise.verification == WRONG]
            if not failed:
                break
            for i in failed:
                logger.warning("Zadanie %d: %s", i + 1, exercises[i].verification_note)
            print(f"Weryfikacja: {len(failed)} zadań z błędem – poprawka {round_no}/{self.max_repair_rounds}.")

            prompt = self.prompt_builder.build_repair(config, [exercises[i] for i in failed])
            try:
                repaired = self._ask(prompt, len(failed))
            except GeminiResponseError as exc:
                logger.warning("Poprawka nieudana: %s", exc)
                break
            for i, exercise in zip(failed, repaired.exercises):
                self.verifier.verify(exercise)
                exercises[i] = exercise

        counts = Counter(exercise.verification for exercise in exercises)
        print(
            f"Weryfikacja SymPy: {counts[OK]} sprawdzonych ✓, {counts[WRONG]} z błędem ⚠, "
            f"{counts[UNVERIFIED]} nie udało się sprawdzić, {counts[NOT_APPLICABLE]} bez obliczeń."
        )
