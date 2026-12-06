import logging

from exercisemaker.gemini_client import GeminiResponseError
from exercisemaker.promp_builder import GenerationConfig, ExerciseSet
from langchain_core.vectorstores import InMemoryVectorStore


logger = logging.getLogger(__name__)


class ExerciseGenerationService:
    """koordynuje proces tworzenia zadan"""
    def __init__(self, material_retriever, prompt_builder, llm_client, max_attempts: int = 3):
        self.material_retriever = material_retriever
        self.prompt_builder = prompt_builder
        self.llm_client = llm_client
        self.max_attempts = max_attempts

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

        for attempt in range(1, self.max_attempts + 1):
            try:
                exercises = self.llm_client.generate(prompt, count=config.liczba_zadan, images=images)
                if len(exercises.exercises) != config.liczba_zadan:
                    raise GeminiResponseError(
                        f"Gemini zwrócił {len(exercises.exercises)} zadań zamiast {config.liczba_zadan}"
                    )
                return exercises
            except GeminiResponseError as exc:
                if attempt == self.max_attempts:
                    raise
                logger.warning("Próba %d/%d nieudana: %s. Ponawiam.", attempt, self.max_attempts, exc)

        raise AssertionError("unreachable")
