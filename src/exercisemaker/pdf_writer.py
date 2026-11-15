from pathlib import Path
from xml.sax.saxutils import escape

from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import getSampleStyleSheet
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import (
    SimpleDocTemplate,
    Paragraph,
    Spacer,
)


class PDFWriter:

    def __init__(self):
        pdfmetrics.registerFont(
            TTFont(
                "DejaVu",
                "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"
            )
        )

        self.styles = getSampleStyleSheet()

        self.styles["Normal"].fontName = "DejaVu"
        self.styles["Title"].fontName = "DejaVu"

    def save(
        self,
        exercise_set: ExerciseSet,
        output_path: str,
        include_answers: bool = True,
    ) -> None:

        Path(output_path).parent.mkdir(
            parents=True,
            exist_ok=True
        )

        document = SimpleDocTemplate(
            output_path,
            pagesize=A4,
        )

        elements = [
            Paragraph("Zestaw ćwiczeń", self.styles["Title"])
        ]

        #escape - wylaczenie specjalnych znakow
        for index, exercise in enumerate(exercise_set.exercises, start=1):
            elements.append(
                Paragraph(
                    f"Zadanie {index}. {escape(exercise.question)}",
                    self.styles["Normal"]
                )
            )

            if include_answers:
                elements.append(
                    Paragraph(
                        f"Odpowiedź: {escape(exercise.answer)}",
                        self.styles["Normal"]
                    )
                )

                elements.append(
                    Paragraph(
                        f"Wyjaśnienie: {escape(exercise.explanation)}",
                        self.styles["Normal"]
                    )
                )

            elements.append(Spacer(1, 20))

        document.build(elements)