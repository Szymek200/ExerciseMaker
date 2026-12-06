from exercisemaker.promp_builder import TYPE_LABELS, ExerciseSet
from exercisemaker.verifier import OK, UNVERIFIED, WRONG
from pathlib import Path
import os
from xml.sax.saxutils import escape

from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import cm
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import (
    KeepTogether,
    SimpleDocTemplate,
    Paragraph,
    Spacer,
)


# Typowe lokalizacje DejaVu: Arch, Debian/Ubuntu, Fedora, macOS (Homebrew), Windows.
FONT_DIRS = [
    "/usr/share/fonts/TTF",
    "/usr/share/fonts/truetype/dejavu",
    "/usr/share/fonts/dejavu-sans-fonts",
    "/usr/share/fonts/dejavu",
    "/opt/homebrew/share/fonts",
    "/Library/Fonts",
    "C:/Windows/Fonts",
]


def find_font(env_name: str, filename: str) -> str | None:
    """Ścieżka z zmiennej środowiskowej albo pierwsza znaleziona w typowych katalogach."""
    override = os.environ.get(env_name)
    if override:
        if not Path(override).is_file():
            raise FileNotFoundError(f"{env_name} wskazuje na nieistniejący plik: {override}")
        return override
    for directory in FONT_DIRS:
        candidate = Path(directory) / filename
        if candidate.is_file():
            return str(candidate)
    return None


def paragraph_text(value: str) -> str:
    return escape(value).replace("\n", "<br/>")


class PDFWriter:

    def __init__(self):
        regular = find_font("EXERCISE_FONT", "DejaVuSans.ttf")
        if regular is None:
            raise FileNotFoundError(
                "Nie znaleziono czcionki DejaVuSans.ttf (potrzebna do polskich znaków i symboli). "
                "Zainstaluj DejaVu albo ustaw EXERCISE_FONT=/ścieżka/do/czcionki.ttf"
            )
        bold = find_font("EXERCISE_FONT_BOLD", "DejaVuSans-Bold.ttf") or regular

        pdfmetrics.registerFont(TTFont("DejaVu", regular))
        pdfmetrics.registerFont(TTFont("DejaVu-Bold", bold))
        pdfmetrics.registerFontFamily("DejaVu", normal="DejaVu", bold="DejaVu-Bold",
                                      italic="DejaVu", boldItalic="DejaVu-Bold")

        base = getSampleStyleSheet()
        self.styles = {
            "title": ParagraphStyle("ExTitle", parent=base["Title"], fontName="DejaVu-Bold", fontSize=16),
            "subtitle": ParagraphStyle("ExSubtitle", parent=base["Normal"], fontName="DejaVu",
                                       fontSize=10, alignment=1, spaceAfter=12),
            "heading": ParagraphStyle("ExHeading", parent=base["Normal"], fontName="DejaVu-Bold",
                                      fontSize=11, leading=15, spaceBefore=10, spaceAfter=4),
            "body": ParagraphStyle("ExBody", parent=base["Normal"], fontName="DejaVu",
                                   fontSize=10.5, leading=15),
            "step": ParagraphStyle("ExStep", parent=base["Normal"], fontName="DejaVu",
                                   fontSize=10.5, leading=15, leftIndent=0.6 * cm,
                                   firstLineIndent=-0.6 * cm, spaceAfter=2),
            "source": ParagraphStyle("ExSource", parent=base["Normal"], fontName="DejaVu",
                                     fontSize=8.5, leading=11, textColor="#666666", spaceBefore=4),
        }

    def _build(self, output_path: Path, title: str, subtitle: str, blocks: list) -> None:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        document = SimpleDocTemplate(
            str(output_path), pagesize=A4, title=title,
            leftMargin=2 * cm, rightMargin=2 * cm, topMargin=2 * cm, bottomMargin=2 * cm,
        )
        elements = [
            Paragraph(paragraph_text(title), self.styles["title"]),
            Paragraph(paragraph_text(subtitle), self.styles["subtitle"]),
        ]
        for block in blocks:
            elements.append(KeepTogether(block))
            elements.append(Spacer(1, 10))
        document.build(elements)

    @staticmethod
    def _points(points: int) -> str:
        if points == 1:
            return "1 pkt"
        return f"0–{points} pkt"

    def save_exercises(self, exercise_set: ExerciseSet, output_path: Path, topic: str) -> None:
        """Arkusz dla ucznia: tylko treści zadań i punktacja."""
        blocks = []
        for index, exercise in enumerate(exercise_set.exercises, start=1):
            blocks.append([
                Paragraph(f"Zadanie {index}. ({self._points(exercise.points)})", self.styles["heading"]),
                Paragraph(paragraph_text(exercise.question), self.styles["body"]),
            ])
        self._build(
            output_path,
            f"Zestaw ćwiczeń: {topic}",
            f"Liczba zadań: {len(exercise_set.exercises)} · Łącznie: {exercise_set.total_points} pkt",
            blocks,
        )

    @staticmethod
    def _verification_badge(exercise) -> str:
        """Oznaczenie wyniku weryfikacji SymPy (puste, gdy nie sprawdzano lub nie dotyczy)."""
        note = paragraph_text(exercise.verification_note)
        if exercise.verification == OK:
            return '<font color="#1a7f37">✓ Wynik sprawdzony automatycznie (SymPy)</font>'
        if exercise.verification == WRONG:
            return (f'<font color="#b42318"><b>⚠ Weryfikacja wykazała niezgodność – sprawdź ręcznie.</b> '
                    f'{note}</font>')
        if exercise.verification == UNVERIFIED:
            return f'<font color="#b54708">? Nie udało się sprawdzić automatycznie: {note}</font>'
        return ""

    def save_answer_key(self, exercise_set: ExerciseSet, output_path: Path, topic: str) -> None:
        """Klucz dla nauczyciela: odpowiedzi, rozwiązania krok po kroku i źródła."""
        blocks = []
        for index, exercise in enumerate(exercise_set.exercises, start=1):
            label = TYPE_LABELS.get(exercise.exercise_type, exercise.exercise_type)
            block = [
                Paragraph(
                    f"Zadanie {index}. ({self._points(exercise.points)}, {label})",
                    self.styles["heading"],
                ),
                Paragraph(paragraph_text(exercise.question), self.styles["body"]),
                Spacer(1, 4),
                Paragraph(f"<b>Odpowiedź:</b> {paragraph_text(exercise.answer)}", self.styles["body"]),
            ]
            badge = self._verification_badge(exercise)
            if badge:
                block.append(Paragraph(badge, self.styles["source"]))
            block.append(Paragraph("<b>Rozwiązanie:</b>", self.styles["body"]))
            for number, step in enumerate(exercise.solution_steps, start=1):
                block.append(Paragraph(f"{number}. {paragraph_text(step)}", self.styles["step"]))
            if exercise.source:
                block.append(Paragraph(f"Źródło: {paragraph_text(exercise.source)}", self.styles["source"]))
            blocks.append(block)
        subtitle = f"Liczba zadań: {len(exercise_set.exercises)} · Łącznie: {exercise_set.total_points} pkt"
        verified = sum(exercise.verification == OK for exercise in exercise_set.exercises)
        flagged = sum(exercise.verification == WRONG for exercise in exercise_set.exercises)
        if verified or flagged:
            subtitle += f" · Sprawdzone w SymPy: {verified}"
            if flagged:
                subtitle += f" · Do ręcznej kontroli: {flagged}"
        self._build(output_path, f"Klucz odpowiedzi i rozwiązania: {topic}", subtitle, blocks)
