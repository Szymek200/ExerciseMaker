from pathlib import Path

from langchain_core.documents import Document
from langchain_core.vectorstores import InMemoryVectorStore

#znajdowanie najbardziej podobnych dokumentow do zapytania
class MaterialRetriever:

    def __init__(self, k: int = 5):
        self.k = k #ile dokumentow ma zwrocic

    def retrieve( self, vector_store: InMemoryVectorStore, query: str) -> list[Document]:

        #Maximal Marginal Relevance
        #podobienstwo do zapytania, roznorodnosc wynikow
        retriever = vector_store.as_retriever(
            search_type="mmr",
            search_kwargs={
                "k": self.k,
                "fetch_k": 40, #wstepna ilosc dokumentow
                "lambda_mult": 0.5 #podobienstwo vs roznorodnosc
            }
        )

        documents = retriever.invoke(query)

        return documents

    #source, page, text
    def format_documents(self, documents: list[Document]) -> str:

        fragments = []

        for doc in documents:

            source = Path(
                doc.metadata.get("source", "Nieznane")
            ).name

            page = doc.metadata.get("page")

            if page is not None:
                source = f"{source}, strona {page + 1}"

            fragments.append(
                f"[Źródło: {source}]\n"
                f"{doc.page_content}"
            )

        return "\n\n".join(fragments)