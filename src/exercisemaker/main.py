
import json
from pathlib import Path
from dataclasses import asdict

from dotenv import load_dotenv

from exercisemaker.pdf_reader import PDFReader
from exercisemaker.pdf_writer import PDFWriter
from exercisemaker.promp_builder import PromptBuilder, GenerationConfig
from exercisemaker.gemini_client import GeminiClient
from exercisemaker.exercise_maker import ExerciseGenerationService


#glowny folder
BASE_DIR = Path(__file__).resolve().parents[2]


def main():

    load_dotenv(BASE_DIR / ".env")

    service = ExerciseGenerationService(
        pdf_reader=PDFReader(),
        prompt_builder=PromptBuilder(),
        llm_client=GeminiClient(),
    )

    config = GenerationConfig(
        liczba_zadan=5,
        poziom="średni",
        rodzaj_zadan="zadania otwarte",
        wskazowki="Zadania mają wymagać rozumowania.",
    )

    #materialy
    pdf_paths = [
        str(BASE_DIR / "materials" / "01_podstawy_pythona.pdf"),
        str(BASE_DIR / "materials" / "02_kolekcje_i_petle.pdf"),
        str(BASE_DIR / "materials" / "03_programowanie_obiektowe.pdf"),
        str(BASE_DIR / "materials" / "notatki.txt"),

    ]


    result = service.generate(
        pdf_paths=pdf_paths,
        config=config,
    )


    pdf_writer = PDFWriter()

    pdf_writer.save(
        exercise_set=result,
        output_path=str(BASE_DIR / "output" / "zadania.pdf"),
    )


    # 6. wynik jako jsonb
"""    print(
        json.dumps(
            asdict(result),
            ensure_ascii=False,
            indent=2,
        )
    )
"""

if __name__ == "__main__":
    main()
