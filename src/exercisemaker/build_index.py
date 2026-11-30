import os

# Wymuszenie lokalnego korzystania z modeli AI
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"


import hashlib
import json
import logging

from pathlib import Path
from dotenv import load_dotenv

from exercisemaker.docling_all import DoclingConverter, prepare_cuda
from exercisemaker.settings import (
    BASE_DIR,
    BOOKS_DIR,
    INDEX_PATH,
    get_material_paths,
)

BATCH_SIZE = 64


def chunk_id(chunk) -> str:
    """tworzenie unikalnego identyfikatora fragmentu
        zeby 2 razy nie robic embeddingu tego samego fragmentu"""
    data = json.dumps(
        [chunk.metadata, chunk.page_content],
        ensure_ascii=False,
        sort_keys=True,
    )

    return hashlib.sha256(
        data.encode("utf-8")
    ).hexdigest()



def save_index(store, path: Path) -> None:

    path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    temporary = path.with_suffix(".tmp")

    store.dump(str(temporary))

    temporary.replace(path)


def build_index() -> None:

    prepare_cuda()

    load_dotenv(BASE_DIR / ".env")


    from langchain_core.vectorstores import InMemoryVectorStore
    from exercisemaker.pdf_reader import PDFReader

 
    paths = get_material_paths(BOOKS_DIR)

    if not paths:
        raise ValueError("Brak podręczników w books/.")

  
    # Najpierw wszystkie konwersje
    converter = DoclingConverter()
    for path in paths:
        if Path(path).suffix.lower() == ".pdf":
            converter.convert(Path(path))

    # Teraz BGE-M3
    from exercisemaker.embeddings import get_embeddings_model
    embeddings = get_embeddings_model()
    reader = PDFReader(converter=converter, cache_only=True)

  
    if INDEX_PATH.exists():

        store = InMemoryVectorStore.load(
            path=str(INDEX_PATH),
            embedding=embeddings,
        )

        print("Wczytano istniejący indeks.")

    else:

        store = InMemoryVectorStore(
            embedding=embeddings
        )

        print("Utworzono nowy indeks.")

  
    existing_ids = set(store.store)

   
    current_ids = set()

    total_added = 0

   
    for number, path in enumerate(paths, start=1):

        print(
            f"\nPodręcznik {number}/{len(paths)}: "
            f"{Path(path).name}"
        )

      
        chunks = reader.read_chunks([path])

        if not chunks:
            raise ValueError(
                f"Brak treści w podręczniku: {path}"
            )

        pending = []

      
        for chunk in chunks:

            chunk.id = chunk_id(chunk)

         
            if chunk.id in current_ids:
                continue

            current_ids.add(chunk.id)

            if chunk.id not in existing_ids:

                pending.append(chunk)

        print(f"Fragmenty: {len(chunks)}")
        print(f"Do osadzenia: {len(pending)}")

 
        for i in range(0, len(pending), BATCH_SIZE):

            batch = pending[i:i + BATCH_SIZE]

            ids = [  chunk.id for chunk in batch ]

            store.add_documents(batch, ids=ids)

           
            save_index(store, INDEX_PATH)

            existing_ids.update(ids)

            total_added += len(batch)

            processed = min(
                i + BATCH_SIZE,
                len(pending)
            )

            print(f"Przetworzono: " f"{processed}/{len(pending)}")

        
        del chunks, pending

        print("Podręcznik przetworzony.")

    stale_ids = existing_ids - current_ids

    if stale_ids:

        store.delete( ids=list(stale_ids) )


    save_index(store, INDEX_PATH)

    print("\nIndeksowanie zakończone.")

    print(f"Wszystkie fragmenty: {len(current_ids)}")
    print(f"Nowe embeddingi: {total_added}")
    print(f"Usunięte fragmenty: {len(stale_ids)}")
    print(f"Baza zapisana w: {INDEX_PATH}")



if __name__ == "__main__":

    logging.basicConfig(level=logging.INFO)

    build_index()