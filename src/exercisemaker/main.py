import argparse
import json
import logging
import re
import unicodedata
from dataclasses import asdict
from datetime import datetime
from pathlib import Path

from dotenv import load_dotenv
from exercisemaker.docling_all import prepare_cuda
from exercisemaker.settings import (
    BASE_DIR, INDEX_PATH, USER_MATERIALS_DIR, OUTPUT_DIR, ensure_not_lfs_pointer, get_material_paths,
)
from exercisemaker.promp_builder import TYPE_CHOICES, ExerciseSet, GenerationConfig


def slugify(text: str, max_length: int = 50) -> str:
    """'Funkcja kwadratowa – łamigłówki' -> 'funkcja-kwadratowa-lamiglowki'"""
    text = text.replace("ł", "l").replace("Ł", "L")
    text = unicodedata.normalize("NFKD", text).encode("ascii", "ignore").decode()
    text = re.sub(r"[^a-zA-Z0-9]+", "-", text).strip("-").lower()
    return text[:max_length].rstrip("-") or "zestaw"


def save_results(result: ExerciseSet, config: GenerationConfig, output_dir: Path, with_key: bool) -> Path:
    """Zapisuje zestaw w osobnym folderze: zadania.pdf, klucz.pdf, zestaw.json."""
    from exercisemaker.pdf_writer import PDFWriter

    stamp = datetime.now().strftime("%Y-%m-%d_%H%M%S")
    folder = output_dir / f"{stamp}_{slugify(config.temat)}"
    folder.mkdir(parents=True, exist_ok=False)

    writer = PDFWriter()
    writer.save_exercises(result, folder / "zadania.pdf", config.temat)
    if with_key:
        writer.save_answer_key(result, folder / "klucz.pdf", config.temat)

    # Surowy wynik: do ponownego renderowania i przyszłej historii w aplikacji.
    payload = {"created": stamp, "config": asdict(config), **asdict(result)}
    (folder / "zestaw.json").write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    return folder


def main():
    logging.basicConfig(level=logging.INFO)

    #Argumenty z konsoli
    parser = argparse.ArgumentParser(description="Generator ćwiczeń z materiałów przetworzonych przez Docling")
    parser.add_argument("--temat", default="Funkcja trygonometryczna")
    parser.add_argument("--liczba-zadan", type=int, default=5)
    parser.add_argument("--typ", choices=TYPE_CHOICES, default="mieszane",
                        help="pamieciowe – definicje, wzory, własności; "
                             "umiejetnosciowe – obliczenia i rozumowanie; mieszane – oba (domyślnie)")
    parser.add_argument("--poziom", default="liceum - zakres podstawowy")
    parser.add_argument("--rodzaj", default="zadania otwarte", help="Rodzaj zadań, np. 'zadania zamknięte ABCD'")
    parser.add_argument("--wskazowki", default="Generuj nowe zadania, a nie kopie zadań z materiałów.",
                        help="Dodatkowe instrukcje dla modelu")
    parser.add_argument("--bez-odpowiedzi", action="store_true", help="Nie twórz pliku klucz.pdf")
    parser.add_argument("--bez-weryfikacji", action="store_true",
                        help="Nie sprawdzaj odpowiedzi w SymPy (i nie poprawiaj błędnych zadań)")
    parser.add_argument("--output-dir", type=Path, default=OUTPUT_DIR,
                        help="Katalog, w którym powstanie folder z wynikami (domyślnie output/)")

    args = parser.parse_args()
    if args.liczba_zadan < 1:
        parser.error("Liczba zadań musi być dodatnia.")

    prepare_cuda()

    load_dotenv(BASE_DIR / ".env")
    if not INDEX_PATH.exists():
        raise FileNotFoundError("RAG nie istnieje\nNajpierw uruchom: uv run python -m exercisemaker.build_index")
    ensure_not_lfs_pointer(INDEX_PATH)

    # Ciężkie importy dopiero po prepare_cuda() (które może zrestartować proces).
    from langchain_core.vectorstores import InMemoryVectorStore
    from exercisemaker.embeddings import get_embeddings_model
    from exercisemaker.exercise_maker import ExerciseGenerationService
    from exercisemaker.gemini_client import GeminiClient
    from exercisemaker.material_retriever import MaterialRetriever
    from exercisemaker.pdf_reader import PDFReader
    from exercisemaker.promp_builder import PromptBuilder
    from exercisemaker.verifier import Verifier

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
    stored = next(iter(vector_store.store.values()), None)
    if stored is not None:
        expected = len(embeddings.embed_query("test"))
        if len(stored["vector"]) != expected:
            raise RuntimeError(
                f"Indeks {INDEX_PATH.name} ma wektory długości {len(stored['vector'])}, "
                f"a obecny model embeddingów daje {expected}. Indeks zbudowano innym modelem.\n"
                "Zbuduj go od nowa: uv run python -m exercisemaker.build_index"
            )
    print("Wczytano bazę wiedzy z podręczników.")
    if user_chunks:
        for i in range(0, len(user_chunks), 20):
            vector_store.add_documents(user_chunks[i:i+20])
        print(f"Dodano {len(user_chunks)} fragmentów użytkownika (tylko na czas uruchomienia).")


    config = GenerationConfig(liczba_zadan=args.liczba_zadan, poziom=args.poziom,
                              temat=args.temat, typ_zadan=args.typ, rodzaj_zadan=args.rodzaj,
                              wskazowki=args.wskazowki, include_images=True)

    with Verifier() as verifier:
        service = ExerciseGenerationService(
            material_retriever=MaterialRetriever(k=15), prompt_builder=PromptBuilder(),
            llm_client=GeminiClient(), verifier=None if args.bez_weryfikacji else verifier,
        )
        result = service.generate(vector_store=vector_store, config=config)

    folder = save_results(result, config, args.output_dir, with_key=not args.bez_odpowiedzi)
    print(f"Zapisano w: {folder}")
    for name in ("zadania.pdf", "klucz.pdf", "zestaw.json"):
        if (folder / name).exists():
            print(f"  - {name}")


if __name__ == "__main__":
    main()
