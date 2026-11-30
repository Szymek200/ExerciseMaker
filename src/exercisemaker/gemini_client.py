
import json

from google import genai
from google.genai import types

from exercisemaker.promp_builder import Exercise, ExerciseSet


class GeminiClient:

    EXERCISE_SCHEMA = {
        "type": "OBJECT",
        "properties": {
            "exercises": {
                "type": "ARRAY",
                "items": {
                    "type": "OBJECT",
                    "properties": {
                        "question": {"type": "STRING"},
                        "answer": {"type": "STRING"},
                        "explanation": {"type": "STRING"},
                        "source": {"type": "STRING"}
                    },
                    "required": [
                        "question",
                        "answer",
                        "explanation",
                        "source"
                    ]
                }
            }
        },
        "required": ["exercises"]
    }

    def __init__(self, model: str = "gemini-2.5-flash"):
        self.client = genai.Client(
            http_options=types.HttpOptions(api_version="v1beta")
        )
        self.model = model

    def generate(self, prompt: str, images: list[tuple[str, bytes]] | None = None) -> ExerciseSet:

        contents = [types.Part.from_text(text=prompt)]
        for label, data in images or []:
            contents.append(types.Part.from_text(text=f"Obraz strony — źródło: {label}"))
            contents.append(types.Part.from_bytes(data=data, mime_type="image/jpeg"))

        response = self.client.models.generate_content(
            model=self.model,
            contents=contents,
            config=types.GenerateContentConfig(
                response_mime_type="application/json",
                response_schema=self.EXERCISE_SCHEMA
            )
        )

        if not response.text:
            raise RuntimeError(
                "Gemini nie zwrócił odpowiedzi."
            )

        data = json.loads(response.text)

        exercises = [
            Exercise(**item)
            for item in data["exercises"]
        ]

        return ExerciseSet(exercises=exercises)
