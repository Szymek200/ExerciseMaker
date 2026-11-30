import os
import torch
from langchain_huggingface import HuggingFaceEmbeddings

EMBEDDING_MODEL = "BAAI/bge-m3"


def get_embeddings_model() -> HuggingFaceEmbeddings:
    """Konfiguracja lokalnego modelu embeddingowego
    Zamiana fragmentu tekstu (chunk) na wektor"""
    
    device = os.environ.get("EXERCISE_EMBEDDING_DEVICE", "cuda" if torch.cuda.is_available() else "cpu")

    batch_size = int(os.environ.get("EXERCISE_EMBEDDING_BATCH", "8"))

    if batch_size < 1:
        raise ValueError("EXERCISE_EMBEDDING_BATCH musi być dodatnie")
    print(f"Embedding model: {EMBEDDING_MODEL}; device: {device}")
    
    return HuggingFaceEmbeddings(
        model_name=EMBEDDING_MODEL,
        model_kwargs={"device": device, "local_files_only": True},
        encode_kwargs={"normalize_embeddings": True, "batch_size": batch_size},
        show_progress=True,
    )
