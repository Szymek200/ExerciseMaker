"""Wspólna konwersja PDF dla RAG oraz samodzielnego eksportu Docling."""
from __future__ import annotations

import argparse
import hashlib
import json
import logging
import os
import sys
import subprocess
import shutil
from importlib.metadata import version
from pathlib import Path
from time import perf_counter
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from docling_core.types.doc import DoclingDocument

BASE_DIR = Path(__file__).resolve().parents[2]
DEFAULT_PDF = Path(__file__).resolve().parent / "test_wykresy_matematyka_liceum.pdf"
OUTPUT_DIR = BASE_DIR / "docling_results"
CACHE_VERSION = 2
EXPORT_VERSION = 2
logger = logging.getLogger(__name__)


def prepare_cuda() -> None:
    """Linux: ustaw ścieżki bibliotek przed importami Docling/PyTorch/ONNX."""

    if not sys.platform.startswith("linux"):
        return
    
    nvidia = Path(sys.prefix) / "lib" / (f"python{sys.version_info.major}.{sys.version_info.minor}" ) / "site-packages" / "nvidia"

    lib_dirs = sorted(str(p) for p in nvidia.glob("*/lib") if p.is_dir())

    current = [p for p in os.environ.get("LD_LIBRARY_PATH", "").split(":") if p]

    missing = [p for p in lib_dirs if p not in current]

    if missing:
        env = os.environ.copy()
        env["LD_LIBRARY_PATH"] = ":".join(missing + current)
        os.execve(sys.executable, [sys.executable, *sys.orig_argv[1:]], env)


class DoclingConverter:
    """Przetwarzanie PDF na ustrukturyzowane dane."""

    def __init__(self, output_dir: Path = OUTPUT_DIR):
        self.output_dir = Path(output_dir)

    def _run_stages(self, pdf_path: Path, out: Path, force: bool) -> Path:
        work = out / "stages"
        if force and work.exists():
            shutil.rmtree(work)

        work.mkdir(parents=True, exist_ok=True)
        stages = ("base", "formula", "classification", "description", "chart")

        checkpoints = [work / f"{i:02d}_{name}.json" for i, name in enumerate(stages, 1)]

        # Wystarczy ostatni ukończony etap. Nie przechowujemy pięciu kopii obrazów.
        completed = max((i for i, path in enumerate(checkpoints) if path.is_file()), default=-1)
        previous = checkpoints[completed] if completed >= 0 else None

        if previous is not None:
            logger.info("Wznawiam po etapie: %s", stages[completed])
            for old in checkpoints[:completed]:
                old.unlink(missing_ok=True)

        for index in range(completed + 1, len(stages)):
            stage = stages[index]
            checkpoint = checkpoints[index]
            command = [sys.executable, "-m", "exercisemaker.docling_stage",
                       stage, str(pdf_path), str(checkpoint)]
            if previous is not None:
                command.extend(["--input", str(previous)])
            logger.info("Etap %d/%d: %s", index + 1, len(stages), stage)
            # Blokujące wywołanie: proces musi zakończyć się przed następnym etapem.
            try:
                subprocess.run(command, check=True)
            except subprocess.CalledProcessError as error:
                raise RuntimeError(f"Etap {stage} nie powiódł się dla {pdf_path.name}. "
                                   f"Kod wyjścia: {error.returncode}. Wznów po usunięciu przyczyny.") from error
            if not checkpoint.is_file():
                raise RuntimeError(f"Brak wyniku etapu {stage}")
            if previous is not None:
                previous.unlink(missing_ok=True)
            previous = checkpoint
        return previous

    def _output_path(self, pdf_path: Path) -> Path:
        """sciezka do folderu zawierajaca przetlumaczony pdf"""
        digest = hashlib.sha256()
        #dorzucamy pelna sciezke pliku
        digest.update(str(pdf_path).encode("utf-8"))
        #wersje bibliotek
        digest.update(f"|{CACHE_VERSION}|{version('docling')}|{version('docling-core')}|".encode())

        #czytamy caly plik, aby rozroznic pliki o tej samej nazwie
        with pdf_path.open("rb") as file:
            for block in iter(lambda: file.read(1024 * 1024), b""):
                digest.update(block)

        return self.output_dir / f"{pdf_path.stem}-{digest.hexdigest()[:20]}"

    @staticmethod
    def _validate_pdf(pdf_path: Path) -> Path:
        """Zwróć bezwzględną ścieżkę do istniejącego pliku PDF."""
        pdf_path = Path(pdf_path).expanduser().resolve()
        if not pdf_path.is_file() or pdf_path.suffix.lower() != ".pdf":
            raise ValueError(f"Nie znaleziono pliku PDF: {pdf_path}")
        return pdf_path

    @staticmethod
    def _has_valid_cache(out: Path) -> bool:
        """Sprawdź wersję manifestu i kompletność bieżącego eksportu."""
        manifest_path = out / "manifest.json"
        if not manifest_path.is_file():
            return False

        try:
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            if manifest["export_version"] != EXPORT_VERSION:
                return False
            if not manifest["pages"]:
                return False

            files = ["document.json", *manifest["tables"], *manifest["pictures"]]
            files.extend(page["markdown"] for page in manifest["pages"])
            return all((out / name).is_file() for name in files)
        except (ValueError, KeyError, TypeError):
            logger.warning("Niepoprawny manifest Docling: %s", manifest_path)
            return False

    @staticmethod
    def _export_pictures(document: DoclingDocument, out: Path, pdf_path: Path) -> list[str]:
        """Zapisz ilustracje i zachowaj ich obrazy w dokumencie."""
        from docling_core.types.doc import ImageRef

        picture_files = []
        for i, picture in enumerate(document.pictures, start=1):
            image = picture.get_image(document)

            if image is None:
                raise RuntimeError(f"Brak obrazu ilustracji {picture.self_ref}: {pdf_path}")
            
            if picture.image is None or picture.image.pil_image is None:

                page_ref = document.pages.get(picture.prov[0].page_no) if picture.prov else None
                dpi = page_ref.image.dpi if page_ref and page_ref.image else 144
                picture.image = ImageRef.from_pil(image, dpi=dpi)

            relative = f"pictures/picture_{i:04d}.png"
            (out / relative).parent.mkdir(parents=True, exist_ok=True)
            image.save(out / relative, format="PNG")
            picture_files.append(relative)
        return picture_files

    @staticmethod
    def _save_document(document: DoclingDocument, out: Path) -> DoclingDocument:
        """Usuń obrazy pełnych stron, zapisz JSON i odtwórz model dokumentu."""
        from docling_core.types.doc import DoclingDocument, ImageRefMode

        for page in document.pages.values():
            page.image = None

        temporary_json = out / "document.tmp.json"
        document.save_as_json(temporary_json, image_mode=ImageRefMode.EMBEDDED)
        temporary_json.replace(out / "document.json")
        return DoclingDocument.model_validate(document.model_dump())

    @staticmethod
    def _export_tables(document: DoclingDocument, out: Path) -> list[str]:
        """Eksportuj tabele do osobnych plików CSV."""
        (out / "tables").mkdir(exist_ok=True)
        table_files = []
        
        for i, table in enumerate(document.tables, start=1):
            relative = f"tables/table_{i:03d}.csv"
            table.export_to_dataframe(doc=document).to_csv(
                out / relative, index=False, encoding="utf-8"
            )
            table_files.append(relative)
        return table_files

    @staticmethod
    def _export_pages(document: DoclingDocument, out: Path, pdf_path: Path) -> list[dict[str, int | str]]:
        """Eksportuj strony do Markdown i zwróć ich wpisy do manifestu."""
        from docling_core.types.doc import ImageRefMode

        (out / "pages").mkdir(exist_ok=True)
        pages = []
        for page_no in sorted(document.pages):
            text = document.export_to_markdown(
                page_no=page_no, image_mode=ImageRefMode.PLACEHOLDER,
                image_placeholder="[Ilustracja na stronie]", enable_chart_tables=True,
                include_annotations=True, escape_underscores=False,
            )
            md = f"pages/page_{page_no:04d}.md"
            (out / md).write_text(text, encoding="utf-8")
            pages.append({"page": page_no, "markdown": md})

        if not pages:
            raise ValueError(f"Docling nie zwrócił stron: {pdf_path}")
        return pages

    @staticmethod
    def _write_manifest(
        out: Path,
        pdf_path: Path,
        pages: list[dict[str, int | str]],
        table_files: list[str],
        picture_files: list[str],
    ) -> None:
        """Zapisz manifest atomowo po zakończeniu wszystkich eksportów."""
        manifest = {
            "export_version": EXPORT_VERSION,
            "source": str(pdf_path),
            "pages": pages,
            "tables": table_files,
            "pictures": picture_files,
        }
        manifest_path = out / "manifest.json"
        temporary = manifest_path.with_suffix(".tmp")
        temporary.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
        temporary.replace(manifest_path)

    def convert(self, pdf_path: Path, force: bool = False, *, cache_only: bool = False) -> Path:
        """Eksportuj artefakty i zwróć katalog z manifestem stron."""
        pdf_path = self._validate_pdf(pdf_path)
        out = self._output_path(pdf_path)

        if not force and self._has_valid_cache(out):
            logger.info("Używam cache Docling: %s", pdf_path.name)
            return out

        if cache_only:
            raise RuntimeError(
                f"Brak kompletnego cache dla {pdf_path}. "
                "Najpierw uruchom konwersję bez modelu embeddingowego."
            )

        from docling_core.types.doc import DoclingDocument

        start = perf_counter()
        out.mkdir(parents=True, exist_ok=True)
        (out / "manifest.json").unlink(missing_ok=True)
        final_stage = self._run_stages(pdf_path, out, force)
        document = DoclingDocument.load_from_json(final_stage)

        # Ilustracje muszą zostać zapisane przed usunięciem obrazów stron.
        picture_files = self._export_pictures(document, out, pdf_path)
        document = self._save_document(document, out)
        table_files = self._export_tables(document, out)
        pages = self._export_pages(document, out, pdf_path)
        self._write_manifest(out, pdf_path, pages, table_files, picture_files)

        # Checkpointy przydają się tylko do wznowienia niedokończonej konwersji.
        shutil.rmtree(out / "stages", ignore_errors=True)
        logger.info(
            "Docling: %s, %d stron, %d grafik, %d tabel, %.1fs",
            pdf_path.name, len(pages), len(picture_files), len(table_files), perf_counter() - start,
        )
        return out


def convert_pdf(pdf_path: Path) -> Path:
    return DoclingConverter().convert(pdf_path)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("pdf", nargs="?", type=Path, default=DEFAULT_PDF)
    parser.add_argument("--force", action="store_true", help="Pomiń cache konwersji.")
    args = parser.parse_args()
    prepare_cuda()
    logging.basicConfig(level=logging.INFO)
    print(DoclingConverter().convert(args.pdf, force=args.force))


if __name__ == "__main__":
    main()