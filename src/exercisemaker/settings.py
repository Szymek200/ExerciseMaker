from pathlib import Path
import os


BASE_DIR = Path(__file__).resolve().parents[2]


# Lokalne modele AI
MODELS_DIR = BASE_DIR / "models"
HUGGINGFACE_DIR = MODELS_DIR / "huggingface"
DOCLING_MODELS_DIR = MODELS_DIR / "docling"

os.environ.setdefault("HF_HOME", str(HUGGINGFACE_DIR))
os.environ.setdefault("DOCLING_ARTIFACTS_PATH", str(DOCLING_MODELS_DIR))

#tryb offline modeli - trzeba je wczesniej pobrac
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")


INDEX_PATH = (
    BASE_DIR
    / "vector_store"
    / "books_index_bge_m3.json"
)

BOOKS_DIR = BASE_DIR / "books"

USER_MATERIALS_DIR = BASE_DIR / "user_materials"

OUTPUT_DIR = BASE_DIR / "output"


def get_material_paths(folder: Path) -> list[str]:
    """Lista ze sciezkami do plikow pdf i txt w folderze
        Nie wchodzi glebiej"""
    return [
        str(file)
        for file in sorted(folder.rglob("*"))
        if file.is_file()
        and file.suffix.lower() in {".pdf", ".txt"}
    ]