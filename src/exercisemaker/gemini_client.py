
import json
import os
import re

from google import genai
from google.genai import errors, types

from exercisemaker.promp_builder import EXERCISE_TYPES, Exercise, ExerciseSet


DEFAULT_MODEL = "gemini-3.8-flash"

# Model sam numeruje kroki ("Krok 2: ..."), a PDF numeruje je ponownie.
STEP_PREFIX = re.compile(r"^\s*krok\s*\d+\s*[.:)\-–]\s*", re.IGNORECASE)


class GeminiResponseError(RuntimeError):
    """Błąd, który ma sens ponowić: pusta/niepoprawna odpowiedź albo chwilowy błąd serwera."""


def exercise_schema(count: int) -> types.Schema:
    string = types.Schema(type=types.Type.STRING)
    fields = ["exercise_type", "question", "points", "answer", "solution_steps", "source"]

    exercise = types.Schema(
        type=types.Type.OBJECT,
        properties={
            "exercise_type": types.Schema(type=types.Type.STRING, enum=list(EXERCISE_TYPES)),
            "question": string,
            "points": types.Schema(type=types.Type.INTEGER, minimum=1, maximum=6),
            "answer": string,
            "solution_steps": types.Schema(type=types.Type.ARRAY, items=string, min_items=1),
            "source": string,
        },
        required=fields,
        property_ordering=fields,
    )

    return types.Schema(
        type=types.Type.OBJECT,
        properties={
            "exercises": types.Schema(
                type=types.Type.ARRAY, items=exercise, min_items=count, max_items=count
            )
        },
        required=["exercises"],
    )


def parse_exercises(text: str) -> ExerciseSet:
    """Zamienia JSON od modelu na obiekty; każdy błąd formatu -> GeminiResponseError."""
    try:
        data = json.loads(text)
        exercises = []
        for item in data["exercises"]:
            if item["exercise_type"] not in EXERCISE_TYPES:
                raise ValueError(f"nieznany typ zadania: {item['exercise_type']!r}")
            steps = [STEP_PREFIX.sub("", str(step)).strip() for step in item["solution_steps"]]
            steps = [step for step in steps if step]
            if not steps:
                raise ValueError("puste rozwiązanie")
            exercises.append(Exercise(
                exercise_type=item["exercise_type"],
                question=str(item["question"]).strip(),
                points=max(1, int(item["points"])),
                answer=str(item["answer"]).strip(),
                solution_steps=steps,
                source=str(item["source"]).strip(),
            ))
    except (ValueError, KeyError, TypeError) as exc:
        raise GeminiResponseError(f"Niepoprawny JSON od Gemini: {exc}") from exc

    return ExerciseSet(exercises=exercises)


class GeminiClient:

    def __init__(self, model: str | None = None):
        self.client = genai.Client(
            http_options=types.HttpOptions(api_version="v1beta")
        )
        # Google regularnie wycofuje stare modele — nazwę zmieniamy w .env, nie w kodzie.
        self.model = model or os.environ.get("GEMINI_MODEL", DEFAULT_MODEL)
        print(f"Model Gemini: {self.model}")

    def generate(
        self,
        prompt: str,
        count: int,
        images: list[tuple[str, bytes]] | None = None,
    ) -> ExerciseSet:

        contents = [types.Part.from_text(text=prompt)]
        for label, data in images or []:
            contents.append(types.Part.from_text(text=f"Obraz strony — źródło: {label}"))
            contents.append(types.Part.from_bytes(data=data, mime_type="image/jpeg"))

        try:
            response = self.client.models.generate_content(
                model=self.model,
                contents=contents,
                config=types.GenerateContentConfig(
                    response_mime_type="application/json",
                    response_schema=exercise_schema(count),
                )
            )
        except errors.ServerError as exc:
            raise GeminiResponseError(f"Błąd serwera Gemini: {exc}") from exc

        if not response.text:
            raise GeminiResponseError("Gemini nie zwrócił odpowiedzi.")

        return parse_exercises(response.text)
