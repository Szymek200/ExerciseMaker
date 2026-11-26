import time
import hashlib

from pathlib import Path
from dotenv import load_dotenv

from langchain_core.vectorstores import InMemoryVectorStore
from exercisemaker.pdf_reader import PDFReader

#PROGRAM DO EMBEDDINGU KSIAZEK
#jest limit dzienny embeddingow

BASE_DIR = Path(__file__).resolve().parents[2]

BOOKS_DIR = BASE_DIR / "books"

INDEX_PATH = (
    BASE_DIR / "vector_store" / "books_index.json"
)

BATCH_SIZE = 20
DELAY = 20


def build_index():

    load_dotenv(BASE_DIR / ".env")

    reader = PDFReader()

    INDEX_PATH.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    paths = [
        str(file)
        for file in sorted(BOOKS_DIR.rglob("*"))
        if file.is_file()
        and file.suffix.lower() in {".pdf", ".txt"}
    ]

    if not paths:
        raise ValueError("Brak podręczników.")

    chunks = reader.read_chunks(paths)

    if not chunks:
        raise ValueError("Brak tekstu w podręcznikach.")

    print(f"Liczba chunków: {len(chunks)}")

    
    if INDEX_PATH.exists():

        vector_store = InMemoryVectorStore.load(
            path=str(INDEX_PATH), #wektory po embeddingu
            embedding=reader.embeddings #model embeddingowy
        )

        print("Wczytano istniejącą bazę.")

    else:

        vector_store = InMemoryVectorStore(
            embedding=reader.embeddings
        )

    # Nadanie fragmentom unikalnych identyfikatorow
    for chunk in chunks:

        content = (  str(chunk.metadata)  + chunk.page_content )

        chunk.id = hashlib.sha256( content.encode("utf-8") ).hexdigest()

    #wszystkie dokumenty odczytane z folderu
    chunk_ids = []

    for chunk in chunks:
        chunk_ids.append(chunk.id)


    # dokumenty istniejace w bazie
    existing_documents = vector_store.get_by_ids(chunk_ids)


    # Utworzenie zbioru identyfikatorów istniejących dokumentów
    existing_ids = set()

    #juz przetworzone embeddingi
    for doc in existing_documents:
        existing_ids.add(doc.id)


    # chunky bez embeddingu
    pending_chunks = []

    for chunk in chunks:
        if chunk.id not in existing_ids:
            pending_chunks.append(chunk)

    print(f"Już zapisano: {len(chunks) - len(pending_chunks)}")
    print(f"Pozostało: {len(pending_chunks)}")

    # Generowanie embeddingów partiami
    for i in range(0, len(pending_chunks), BATCH_SIZE):

        batch = pending_chunks[i:i + BATCH_SIZE]

        for attempt in range(5):

            try:

                vector_store.add_documents(batch)

                break

            except Exception as error:

                if "429" not in str(error):
                    raise

                if attempt == 4:
                    raise

                print("Limit API. Czekam 65 sekund...")
                time.sleep(65)

        # Zapis tymczasowy chroni poprzedni indeks
        temp_path = INDEX_PATH.with_suffix(".tmp")

        vector_store.dump(str(temp_path))

        temp_path.replace(INDEX_PATH)

        processed = min(
            i + BATCH_SIZE,
            len(pending_chunks)
        )

        print(
            f"Przetworzono: "
            f"{processed}/{len(pending_chunks)}"
        )

        if processed < len(pending_chunks):
            time.sleep(DELAY)

    print("Indeksowanie zakończone.")
    print(f"Baza zapisana w: {INDEX_PATH}")


if __name__ == "__main__":
    build_index()