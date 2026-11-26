
from exercisemaker.promp_builder import GenerationConfig, ExerciseSet
from langchain_core.vectorstores import InMemoryVectorStore


class ExerciseGenerationService:

    def __init__(
        self,
        material_retriever,
        prompt_builder,
        llm_client
    ):

        self.material_retriever = material_retriever
        self.prompt_builder = prompt_builder
        self.llm_client = llm_client

    def generate(
        self,
        vector_store: InMemoryVectorStore,
        config: GenerationConfig
    ) -> ExerciseSet:

        documents = self.material_retriever.retrieve(
            vector_store=vector_store,
            query=config.temat
        )

        if not documents:
            raise ValueError("Nie znaleziono materiałów.")

        materials = self.material_retriever.format_documents(
            documents
        )
        print(f"Wyznaczenie potrzebnych materialow {len(materials)}")

        prompt = self.prompt_builder.build(
            materials,
            config
        )
        
        print("Stworzenie promptu")
        
        exercises = self.llm_client.generate(prompt)
        print("Odpowiedz wygenerowana")
        return exercises
