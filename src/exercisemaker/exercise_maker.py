
from exercisemaker.promp_builder import GenerationConfig, ExerciseSet

class ExerciseGenerationService:

    def __init__(self, pdf_reader, prompt_builder, llm_client):
        self.pdf_reader = pdf_reader
        self.prompt_builder = prompt_builder
        self.llm_client = llm_client

    def generate(
        self,
        pdf_paths: list[str],
        config: GenerationConfig
    ) -> ExerciseSet:

     
        materials = self.pdf_reader.read_many(pdf_paths)

        prompt = self.prompt_builder.build(
            materials, config
        )

        exercises = self.llm_client.generate(prompt)

        return exercises
