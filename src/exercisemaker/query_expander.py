"""Planowanie dydaktyczne przed wyszukiwaniem RAG."""
from dataclasses import dataclass
import json
from exercisemaker.gemini_client import GeminiResponseError
from exercisemaker.promp_builder import GenerationConfig


@dataclass(frozen=True)
class PlannedTopic:
    topic_id: str
    query: str
    exercise_count: int


class QueryExpander:
    def __init__(self, llm_client, max_topics: int = 5):
        if max_topics < 1:
            raise ValueError("max_topics musi być dodatnie")
        self.llm_client = llm_client
        self.max_topics = max_topics

    def expand(self, config: GenerationConfig) -> list[PlannedTopic]:
        limit = min(self.max_topics, config.liczba_zadan)
        if limit < 1:
            raise ValueError("Liczba zadań musi być dodatnia")
        request = json.dumps({
            "temat": config.temat, "poziom": config.poziom,
            "typ_zadan": config.typ_zadan, "rodzaj_zadan": config.rodzaj_zadan,
            "wskazowki": config.wskazowki, "liczba_zadan": config.liczba_zadan,
        }, ensure_ascii=False)
        prompt = f"""Jesteś nauczycielem matematyki. Zaplanuj zestaw ćwiczeń.
Dane użytkownika: {request}
Podziel temat na od 1 do {limit} różnych zagadnień, w zakresie podanego tematu i poziomu.
Każde query ma być krótkim, samodzielnym zapytaniem do podręczników, zawierającym kontekst tematu.
Przydziel każdemu zagadnieniu dodatnią liczbę zadań (exercise_count).
Suma musi wynosić dokładnie {config.liczba_zadan}. Nie generuj jeszcze zadań.
Zwróć obiekt JSON z tablicą topics zawierającą query i exercise_count."""
        data = self.llm_client.generate_plan(prompt, limit)
        try:
            rows = data["topics"]
            if not isinstance(rows, list) or not 1 <= len(rows) <= limit:
                raise ValueError("Nieprawidłowa liczba zagadnień")
            plan, seen = [], set()
            for i, row in enumerate(rows, 1):
                query = row["query"].strip()
                count = row["exercise_count"]
                key = " ".join(query.casefold().split())
                if not query or key in seen or type(count) is not int or count < 1:
                    raise ValueError("Puste/powtórzone zagadnienie lub nieprawidłowa liczba zadań")
                seen.add(key)
                plan.append(PlannedTopic(f"T{i}", query, count))
            if sum(p.exercise_count for p in plan) != config.liczba_zadan:
                raise ValueError("Suma zadań w planie jest nieprawidłowa")
            return plan
        except (KeyError, TypeError, ValueError, AttributeError) as exc:
            raise GeminiResponseError(f"Nieprawidłowy plan: {exc}") from exc
