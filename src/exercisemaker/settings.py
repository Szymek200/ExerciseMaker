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


LFS_POINTER_PREFIX = b"version https://git-lfs.github.com/spec/"


def is_lfs_pointer(path: Path) -> bool:
    """Plik z repo pobrany bez `git lfs pull` to kilkusetbajtowy wskaźnik, nie dane."""
    try:
        with path.open("rb") as file:
            return file.read(len(LFS_POINTER_PREFIX)) == LFS_POINTER_PREFIX
    except OSError:
        return False


def ensure_not_lfs_pointer(path: Path) -> None:
    if is_lfs_pointer(path):
        raise RuntimeError(
            f"{path} to wskaźnik Git LFS, a nie właściwy plik.\n"
            "Zainstaluj git-lfs i pobierz dane: git lfs install && git lfs pull"
        )


def get_material_paths(folder: Path) -> list[str]:
    """Lista ścieżek do plików PDF i TXT w folderze (rekurencyjnie, z podkatalogami)."""
    paths = [
        file
        for file in sorted(folder.rglob("*"))
        if file.is_file()
        and file.suffix.lower() in {".pdf", ".txt"}
    ]
    for path in paths:
        ensure_not_lfs_pointer(path)
    return [str(path) for path in paths]