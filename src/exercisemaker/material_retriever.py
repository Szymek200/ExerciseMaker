import logging
from pathlib import Path
import random

from langchain_core.documents import Document
from langchain_core.vectorstores import InMemoryVectorStore


logger = logging.getLogger(__name__)


def render_pdf_page(source: Path, page_no: int, max_side: int = 1800) -> bytes:
    """Renderuje jedną stronę w RAM, bez plików tymczasowych i bez GPU."""
    import pymupdf

    with pymupdf.open(str(source)) as pdf:
        if not 0 <= page_no < len(pdf):
            raise IndexError(f"Nieprawidłowy numer strony: {page_no}")
        
        page = pdf.load_page(page_no)
        scale = min(2.0, max_side / max(page.rect.width, page.rect.height))
        pix = page.get_pixmap(matrix=pymupdf.Matrix(scale, scale),
                              colorspace=pymupdf.csRGB, alpha=False)
        return pix.tobytes("jpeg", jpg_quality=90)


class MaterialRetriever:
    def __init__(self, k: int = 5):
        self.k = k

    """
    def retrieve(self, vector_store: InMemoryVectorStore, query: str) -> list[Document]:
        retriever = vector_store.as_retriever(search_type="mmr", search_kwargs={
            "k": self.k, "fetch_k": max(40, self.k), "lambda_mult": 0.5,
        })
        return retriever.invoke(query)
    """

    def retrieve( self, vector_store: InMemoryVectorStore, query: str) -> list[Document]:

        retriever = vector_store.as_retriever(
            search_type="mmr",
            search_kwargs={
                "k": self.k * 2,
                "fetch_k": max(60, self.k * 4),
                "lambda_mult": 0.5,
            }
        )

        documents = retriever.invoke(query)

        return random.sample(
            documents,
            k=min(self.k, len(documents))
        )


    @staticmethod
    def source_label(doc: Document) -> str:
        source = Path(doc.metadata.get("source", "Nieznane"))
        # Rozróżniamy książki o identycznych nazwach w różnych podkatalogach.
        from exercisemaker.settings import BASE_DIR
        try:
            label = source.relative_to(BASE_DIR).as_posix()
        except ValueError:
            label = source.as_posix()
        page = doc.metadata.get("page")
        if page is not None:
            label += f", strona {page + 1}"
        return label

    def format_documents(self, documents: list[Document]) -> str:
        return "\n\n".join(f"[Źródło: {self.source_label(doc)}]\n{doc.page_content}" for doc in documents)

    def collect_images(self, documents: list[Document], max_images: int = 5,
                       max_bytes: int = 8 * 1024 * 1024) -> list[tuple[str, bytes]]:
        """Renderuje tylko unikalne strony wybrane przez RAG."""
        images, seen = [], set()
        remaining = max_bytes

        for doc in documents:
            if len(images) >= max_images or remaining <= 0:
                break
            source = doc.metadata.get("source")
            page_no = doc.metadata.get("page")

            if not source or not isinstance(page_no, int):
                continue

            path = Path(source).resolve()

            if path.suffix.lower() != ".pdf":
                continue

            key = (path, page_no)
            if key in seen:
                continue
            seen.add(key)
            
            try:
                data = render_pdf_page(path, page_no)
            except (OSError, RuntimeError, ValueError, IndexError) as exc:
                logger.warning("Nie można wyrenderować %s, strona %s: %s", path, page_no + 1, exc)
                continue
            if len(data) > remaining:
                continue
            remaining -= len(data)
            images.append((self.source_label(doc), data))
        return images
