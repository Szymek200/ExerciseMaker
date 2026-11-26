from pathlib import Path
from dotenv import load_dotenv

from langchain_core.vectorstores import InMemoryVectorStore

from exercisemaker.pdf_reader import PDFReader
from exercisemaker.pdf_writer import PDFWriter
from exercisemaker.promp_builder import PromptBuilder, GenerationConfig
from exercisemaker.gemini_client import GeminiClient
from exercisemaker.exercise_maker import ExerciseGenerationService
from exercisemaker.material_retriever import MaterialRetriever


"""
glowny program
uv run python -m exercisemaker.main

embedding ksiazek
uv run python -m exercisemaker.build_index
"""


BASE_DIR = Path(__file__).resolve().parents[2]

INDEX_PATH = BASE_DIR / "vector_store" / "books_index.json"

USER_MATERIALS_DIR = BASE_DIR / "user_materials"

OUTPUT_DIR = BASE_DIR / "output"


def get_material_paths(folder: Path) -> list[str]:

    return [
        str(file)
        for file in sorted(folder.rglob("*"))
        if file.is_file()
        and file.suffix.lower() in {".pdf", ".txt"}
    ]


def main():

    load_dotenv(BASE_DIR / ".env")

    reader = PDFReader()


    if not INDEX_PATH.exists():

        raise FileNotFoundError(
            "Najpierw uruchom build_index.py"
        )

    
    vector_store = InMemoryVectorStore.load(
        path=str(INDEX_PATH),
        embedding=reader.embeddings
    )

    print("Wczytano bazę wiedzy z podręczników.")

    #materialy uzytkownika
    user_paths = get_material_paths(USER_MATERIALS_DIR)

    
    """
    if user_paths:

        user_chunks = reader.read_chunks(user_paths)

        if user_chunks:
            #vector_store.add_documents(user_chunks)

        print(
            f"Dodano {len(user_chunks)} "
            f"chunków użytkownika."
        )
"""
    # 5. Utworzenie serwisu
    service = ExerciseGenerationService(
        material_retriever=MaterialRetriever(k=15),
        prompt_builder=PromptBuilder(),
        llm_client=GeminiClient(),
    )

    config = GenerationConfig(
        liczba_zadan=5,
        poziom="liceum - zakres podstawowy",
        rodzaj_zadan="zadania otwarte",
        temat="Funkcja trygonometryczna",
        wskazowki=(
            "Generuj nowe zadania. "
            "Przedstaw rozwiązania krok po kroku."
        ),
    )

  
    result = service.generate(
        vector_store=vector_store,
        config=config
    )


    pdf_writer = PDFWriter()

    pdf_writer.save(
        exercise_set=result,
        output_path=str(OUTPUT_DIR / "zadania.pdf")
    )


if __name__ == "__main__":
    main()