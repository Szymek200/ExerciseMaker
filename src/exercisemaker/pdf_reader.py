from pathlib import Path
from dotenv import load_dotenv

from langchain_community.document_loaders import (
    PyPDFLoader,
    TextLoader
)
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.vectorstores import InMemoryVectorStore
from langchain_google_genai import GoogleGenerativeAIEmbeddings

load_dotenv()


class PDFReader:

    def __init__(self):

        self.splitter = RecursiveCharacterTextSplitter(
            chunk_size=1000,
            chunk_overlap=200,
            add_start_index=True
        )

        self.embeddings = GoogleGenerativeAIEmbeddings(
            model="models/gemini-embedding-001"
        )

    def read_pdf(self, path: str) -> list[Document]:

        loader = PyPDFLoader(path)

        documents = loader.load()

        #cleaning empty pages
        documents = [
            doc for doc in documents
            if doc.page_content.strip()
        ]

        if not documents:
            raise ValueError(
                f"Nie znaleziono tekstu w pliku: {path}"
            )

        return documents

    def read_txt(self, path: str) -> list[Document]:

        loader = TextLoader(
            path,
            encoding="utf-8-sig"
        )

        documents = loader.load()

        if not documents or not documents[0].page_content.strip():
            raise ValueError(
                f"Plik tekstowy jest pusty: {path}"
            )

        return documents

    def read_chunks(self, paths: list[str]) -> list[Document]:

        materials = []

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

            materials.extend(documents)

        if not materials:
            return []

        chunks = self.splitter.split_documents(materials)

        return chunks


    def read_many(self, paths: list[str]) -> InMemoryVectorStore:

        chunks = self.read_chunks(paths)

        vector_store = InMemoryVectorStore(
            embedding=self.embeddings
        )

        if chunks:
            vector_store.add_documents(chunks)

        return vector_store