import json

from pathlib import Path

from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

from exercisemaker.docling_all import DoclingConverter


class PDFReader:

    def __init__(self, converter=None, *, cache_only: bool = False):
        self.cache_only = cache_only

        #odczyt z pdf na Markdown - czytelny tekst
        self.converter = (
            converter
            if converter is not None
            else DoclingConverter()
        )

        self.splitter = RecursiveCharacterTextSplitter(
            chunk_size=1500,
            chunk_overlap=200,
            add_start_index=True,
            separators=["\n\n", "\n", " ", ""],
        )

    def read_pdf(self, path: str) -> list[Document]:

        #konwersja i podzial na poszczegolne strony w pliku
        output = self.converter.convert(Path(path), cache_only=self.cache_only)

        #spis tresci do odczytanego pdf
        manifest = json.loads((output / "manifest.json").read_text(encoding="utf-8"))

        documents = []

        for page in manifest["pages"]:

            text = (output / page["markdown"]).read_text(encoding="utf-8").strip()

            if not text:

                text = (
                    "[Strona bez tekstu rozpoznanego "
                    "przez Docling]"
                )

            metadata = {
                "source": str(Path(path).resolve()),
                "page": int(page["page"]) - 1,
                "format": "pdf",
                "parser": "docling",
            }

            documents.append(Document(page_content=text, metadata=metadata)
            )

        if not documents:

            raise ValueError(f"Nie znaleziono treści w pliku: {path}")

        return documents

    def read_txt(self, path: str) -> list[Document]:

        text = Path(path).read_text(encoding="utf-8-sig").strip()

        if not text:

            raise ValueError(
                f"Plik tekstowy jest pusty: {path}"
            )

        return [
            Document(
                page_content=text,
                metadata={
                    "source": str(Path(path).resolve()),
                    "format": "txt"
                }
            )
        ]

    def read_chunks(self, paths: list[str]) -> list[Document]:

        chunks = []

        for path in paths:

            extension = Path(path).suffix.lower()

            if extension == ".pdf":

                documents = self.read_pdf(path)

            elif extension == ".txt":

                documents = self.read_txt(path)

            else:

                raise ValueError(
                    f"Nieobsługiwany format: {extension}"
                )

            chunks.extend(self.splitter.split_documents(documents))

        return chunks