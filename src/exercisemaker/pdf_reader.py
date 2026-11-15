
from pathlib import Path
import pymupdf


class PDFReader:

    def read_pdf(self, path: str) -> str:
        fragments = []

        with pymupdf.open(path) as document:
            for page_number, page in enumerate(document, 1):
                text = page.get_text("text", sort=True)

                if text.strip():
                    fragments.append(
                        f"[Strona {page_number}]\n{text}"
                    )

        if not fragments:
            raise ValueError(
                f"Nie znaleziono tekstu w pliku: {path}"
            )

        return "\n\n".join(fragments)

    def read_txt(self, path: str) -> str:
        text = Path(path).read_text(
            encoding="utf-8-sig"
        )

        if not text.strip():
            raise ValueError(
                f"Plik tekstowy jest pusty: {path}"
            )

        return text

    def read_many(self, paths: list[str]) -> str:
        materials = []

        for path in paths:
            file = Path(path)
            extension = file.suffix.lower()

            if extension == ".pdf":
                text = self.read_pdf(path)

            elif extension == ".txt":
                text = self.read_txt(path)

            else:
                raise ValueError(
                    f"Nieobsługiwany format pliku: {extension}"
                )

            materials.append(
                f"[Dokument: {file.name}]\n{text}"
            )
        return materials
