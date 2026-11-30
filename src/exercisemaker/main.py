import argparse
import logging
from dotenv import load_dotenv
from exercisemaker.docling_all import prepare_cuda
from exercisemaker.settings import BASE_DIR, INDEX_PATH, USER_MATERIALS_DIR, OUTPUT_DIR, get_material_paths
from langchain_core.vectorstores import InMemoryVectorStore
from exercisemaker.pdf_reader import PDFReader
from exercisemaker.pdf_writer import PDFWriter
from exercisemaker.promp_builder import PromptBuilder, GenerationConfig
from exercisemaker.gemini_client import GeminiClient
from exercisemaker.exercise_maker import ExerciseGenerationService
from exercisemaker.material_retriever import MaterialRetriever
from exercisemaker.embeddings import get_embeddings_model



def main():

    #Argumenty z konsoli
    parser = argparse.ArgumentParser(description="Generator ćwiczeń z materiałów przetworzonych przez Docling")
    parser.add_argument("--temat", default="Funkcja trygonometryczna")
    parser.add_argument("--liczba-zadan", type=int, default=5)
    parser.add_argument("--bez-odpowiedzi", action="store_true")

    args = parser.parse_args()
    if args.liczba_zadan < 1:
        parser.error("Liczba zadań musi być dodatnia.")

    prepare_cuda()

    load_dotenv(BASE_DIR / ".env")
    if not INDEX_PATH.exists():
        raise FileNotFoundError("RAG nie istnieje\nNajpierw uruchom: uv run python -m exercisemaker.build_index")

    # Konwersja dodatkowych materiałów przed załadowaniem BGE-M3.
    reader = PDFReader()
    user_paths = get_material_paths(USER_MATERIALS_DIR)
    user_chunks = reader.read_chunks(user_paths) if user_paths else []

    embeddings = get_embeddings_model()

    #wektor(embedding), orginalny tekst(chunk), metadane
    vector_store = InMemoryVectorStore.load(
        path=str(INDEX_PATH),
        embedding=embeddings
    )
    print("Wczytano bazę wiedzy z podręczników.")
    if user_chunks:
        for i in range(0, len(user_chunks), 20):
            vector_store.add_documents(user_chunks[i:i+20])
        print(f"Dodano {len(user_chunks)} fragmentów użytkownika (tylko na czas uruchomienia).")


    service = ExerciseGenerationService(material_retriever=MaterialRetriever(k=15),
                                       prompt_builder=PromptBuilder(), llm_client=GeminiClient())
    
    config = GenerationConfig(liczba_zadan=args.liczba_zadan, poziom="liceum - zakres podstawowy",
                              rodzaj_zadan="zadania otwarte", temat=args.temat,
                              wskazowki="Generuj nowe zadania. Przedstaw rozwiązania krok po kroku.",
                              include_images=True)

    
    result = service.generate(vector_store=vector_store, config=config)

    output = OUTPUT_DIR / "zadania.pdf"
    
    PDFWriter().save(result, str(output), include_answers=not args.bez_odpowiedzi)
    print(f"Zapisano: {output}")


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    main()
