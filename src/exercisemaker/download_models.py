"""Jednorazowe pobranie lokalnych modeli ExerciseMaker.

Uruchom: uv run --locked python -m exercisemaker.download_models
"""

"""
CALA PROCEDURA POBIERANIA REPO

git clone ADRES_REPOZYTORIUM
cd ExerciseMaker

uv sync --locked

uv run --locked python -m exercisemaker.download_models

uv run --locked --offline python -m exercisemaker.build_index

"""


import os
import subprocess
import sys
from pathlib import Path

from exercisemaker.docling_all import prepare_cuda


def main() -> None:
    prepare_cuda()

    from exercisemaker.settings import HUGGINGFACE_DIR, DOCLING_MODELS_DIR

    # Tryb online tylko w tym procesie i jego procesach potomnych.
    # Koniecznie przed importem bibliotek Hugging Face / Transformers.
    os.environ["HF_HUB_OFFLINE"] = "0"
    os.environ["TRANSFORMERS_OFFLINE"] = "0"
    os.environ["HF_DATASETS_OFFLINE"] = "0"

    hf_dir = Path(os.environ.get("HF_HOME", str(HUGGINGFACE_DIR))).expanduser().resolve()
    docling_dir = Path(os.environ.get("DOCLING_ARTIFACTS_PATH", str(DOCLING_MODELS_DIR))).expanduser().resolve()
    os.environ["HF_HOME"] = str(hf_dir)
    os.environ["DOCLING_ARTIFACTS_PATH"] = str(docling_dir)
    hf_dir.mkdir(parents=True, exist_ok=True)
    docling_dir.mkdir(parents=True, exist_ok=True)

    print(f"Hugging Face: {hf_dir}", flush=True)
    print(f"Docling: {docling_dir}", flush=True)

    print("\n[1/3] Modele Doclinga", flush=True)
    # Oficjalny downloader zachowuje strukturę katalogów wymaganą przez Docling.
    tools = Path(sys.executable).parent / ("docling-tools.exe" if os.name == "nt" else "docling-tools")
    subprocess.run([
        str(tools), "models", "download",
        "--output-dir", str(docling_dir),
        "layout", "tableformer", "code_formula", "picture_classifier",
        "smolvlm", "granite_chart_extraction_v4",
    ], check=True)

    print("\n[2/3] EasyOCR: polski i angielski", flush=True)
    import easyocr

    ocr_dir = docling_dir / "EasyOcr"
    ocr_dir.mkdir(parents=True, exist_ok=True)
    reader = easyocr.Reader(
        ["pl", "en"], gpu=False,
        model_storage_directory=str(ocr_dir), download_enabled=True,
    )
    del reader
    # Sprawdź także inicjalizację bez możliwości pobierania.
    reader = easyocr.Reader(
        ["pl", "en"], gpu=False,
        model_storage_directory=str(ocr_dir), download_enabled=False,
    )
    del reader

    print("\n[3/3] Model embeddingów", flush=True)
    from exercisemaker.embeddings import EMBEDDING_MODEL
    from sentence_transformers import SentenceTransformer

    model = SentenceTransformer(EMBEDDING_MODEL, device="cpu", local_files_only=False)
    del model
    model = SentenceTransformer(EMBEDDING_MODEL, device="cpu", local_files_only=True)
    del model

    print("\nPobieranie zakończone. EasyOCR i embeddingi przeszły test lokalnego ładowania.", flush=True)
    print("Uruchom: uv run --locked --offline python -m exercisemaker.build_index", flush=True)


if __name__ == "__main__":
    main()
