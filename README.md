# Exercise Maker


Generator zestawów ćwiczeń edukacyjnych na podstawie podręczników i dodatkowych materiałów użytkownika. Projekt wykorzystuje RAG (Retrieval-Augmented Generation): wyszukuje fragmenty materiałów związane z wybranym tematem, a następnie przekazuje je do Gemini, które tworzy zadania, odpowiedzi i wyjaśnienia. Wynik zapisywany jest do PDF.

Domyślna konfiguracja jest przygotowana pod zadania otwarte z matematyki na poziomie liceum (zakres podstawowy). Temat można zmieniać z poziomu terminala.

## 1. Jak działa projekt?

Projekt składa się z dwóch niezależnych etapów:

**Budowa bazy wiedzy — `build_index.py` (zawsze offline):**

```text
books/ (PDF, TXT)
    |
    v
Docling (PDF -> tekst, wzory, ilustracje, tabele, wykresy)
    |
    v
docling_results/ (cache konwersji PDF)
    |
    v
Podział tekstu na fragmenty (chunking); TXT trafia tutaj bez Doclinga
    |
    v
BAAI/bge-m3 (embeddingi)
    |
    v
vector_store/books_index_bge_m3.json
```

**Generowanie ćwiczeń — `main.py` (wymaga internetu do Gemini):**

```text
Temat + konfiguracja zadań + istniejący indeks podręczników
    + materiały użytkownika z user_materials/ (jeśli są dostępne)
    |
    v
Wyszukiwanie semantyczne (RAG / MMR)
    |
    v
Prompt + automatycznie renderowane obrazy wybranych stron PDF
    |
    v
Gemini (domyślnie gemini-3.8-flash) -> odpowiedź JSON
    |
    v
Weryfikacja wyników w SymPy -> poprawka błędnych zadań przez Gemini
    |
    v
ReportLab -> output/<data>_<temat>/zadania.pdf + klucz.pdf
```

Indeks buduje się raz, a następnie aktualizuje po zmianie podręczników. Nie trzeba ponownie analizować wszystkich książek przed każdym generowaniem zadań.

## 2. Wymagania i przygotowanie środowiska

- Python **3.14** (zgodnie z `pyproject.toml` i `uv.lock`; `req.txt` to eksport z `uv.lock`).
- [uv](https://docs.astral.sh/uv/getting-started/installation/) — menedżer środowisk i zależności Pythona.
- Zalecany Linux oraz karta NVIDIA ze sterownikiem zgodnym z wersją CUDA używaną przez zainstalowany PyTorch/ONNX Runtime. Można próbować pracy na CPU, ale przetwarzanie dokumentów będzie wolniejsze i nadal wymaga zgodnych bibliotek.
- Wolne miejsce na modele, biblioteki, cache Doclinga i indeks; pełne pobranie modeli może zajmować wiele GB.
- Dostęp do internetu podczas pierwszej instalacji i pobierania modeli, a później do generowania zadań przez Gemini.
- Czcionka DejaVu Sans lub inny plik TTF obsługujący polskie znaki i potrzebne symbole matematyczne.

Komendy poniżej są przeznaczone dla Bash (Linux). Uruchamiaj je z głównego katalogu projektu, obok `pyproject.toml`. Zakładana struktura to `src/exercisemaker/` (wynika z importów i sposobu wyznaczania `BASE_DIR`). Jeżeli otrzymałeś luźne pliki, umieść je w tym katalogu pod oryginalnymi nazwami, bez dopisków w nawiasach. Pakiet powinien mieć również `__init__.py` (jeśli go brakuje, utwórz go zgodnie z sekcją 3.2).

### 2.1. Instalacja przez uv — zalecana

Jeżeli nie masz uv, na Linuxie można go zainstalować poleceniem:

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh
```

Po instalacji otwórz ponownie terminal. Następnie w katalogu projektu:

```bash
uv --no-offline python install 3.14
uv sync --no-offline --locked --python 3.14
```

`uv sync` tworzy `.venv`, instaluje projekt i zależności. `--locked` pilnuje, aby nie aktualizować samoczynnie dostarczonego `uv.lock`. Nie instaluj równocześnie `onnxruntime` i `onnxruntime-gpu` — projekt przypina wariant GPU, a konfiguracja uv wyklucza wariant CPU.

Na Debianie/Ubuntu, jeśli brakuje domyślnej czcionki:

```bash
sudo apt install fonts-dejavu-core
```

### 2.2. Alternatywnie: instalacja z `req.txt`

Do projektu dołączony jest `req.txt` wyeksportowany z istniejącego `uv.lock` (konkretne wersje, również zależności pośrednie i znaczniki platform). Nie jest to osobna konfiguracja CPU.

```bash
uv venv --no-offline --python 3.14
source .venv/bin/activate
uv pip install --no-offline -r req.txt
export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}"
```

Ustawienie `PYTHONPATH` udostępnia pakiet bez instalowania go osobno. W tej metodzie można korzystać bezpośrednio z `python -m ...`, albo z poleceń `uv run --no-sync ...` (dodaj tę flagę do przykładów poniżej) (nie wykonają ponownej synchronizacji). Po zmianie zależności projektu zaktualizuj lockfile świadomie i wyeksportuj plik ponownie:

```bash
uv export --frozen --no-emit-project --no-hashes --no-annotate -o req.txt
```

Na platformach, na których przypięty `onnxruntime-gpu` lub PyTorch nie ma zgodnego pakietu, instalacja może wymagać zmiany konfiguracji zależności i ponownego utworzenia lockfile. Sam wybór `cpu` nie rozwiązuje problemów instalacyjnych.

### 2.3. Konfiguracja i klucz Gemini

Utwórz plik `.env` w katalogu głównym projektu (nie w `src/exercisemaker/`):

```dotenv
GEMINI_API_KEY=TU_WSTAW_SWÓJ_KLUCZ
EXERCISE_DOCLING_DEVICE=cuda
EXERCISE_EMBEDDING_DEVICE=cuda
EXERCISE_EMBEDDING_BATCH=8

# Model Gemini (Google wycofuje stare modele — wtedy zmień tylko tę linię)
GEMINI_MODEL=gemini-3.8-flash

# Etapy Doclinga do pominięcia. Odczyt wykresów (granite-vision 4B) wymaga ~8 GB VRAM:
# na GPU z 6 GB ustaw chart.
EXERCISE_DOCLING_SKIP=chart
```

Klucz API można utworzyć w [Google AI Studio](https://aistudio.google.com/apikey). Nie jest potrzebny do budowy indeksu. Nie dodawaj `.env` do Git. `GeminiClient` korzysta z automatycznego odczytu klucza przez SDK Google.

Jeżeli nie masz karty NVIDIA lub CUDA nie działa, zmień oba ustawienia urządzeń na `cpu`:

```dotenv
EXERCISE_DOCLING_DEVICE=cpu
EXERCISE_EMBEDDING_DEVICE=cpu
EXERCISE_EMBEDDING_BATCH=4
```

Docling domyślnie oczekuje `cuda`, natomiast BGE-M3 sam wybiera CUDA albo CPU, jeżeli nie ustawiono zmiennej urządzenia.

Sprawdzenie dostępności CUDA i providerów ONNX:

```bash
uv run --no-sync python -c "import torch; print(torch.__version__, torch.version.cuda, torch.cuda.is_available())"
uv run --no-sync python -c "import torch; import onnxruntime as ort; print(ort.get_available_providers())"
```

`torch.cuda.is_available()` powinno zwrócić `True` przy pracy na NVIDIA. Samo pojawienie się `CUDAExecutionProvider` na liście ONNX nie gwarantuje, że wszystkie biblioteki GPU zostaną poprawnie załadowane. Projekt zawiera funkcję `prepare_cuda()`, która na Linuxie dodaje ścieżki bibliotek NVIDIA dostarczonych z pakietami Python.

## 3. Pobranie modeli AI przed pracą offline

Modele używane lokalnie:

| Model / grupa modeli | Zastosowanie |
| --- | --- |
| Docling: modele layout, OCR, TableFormer | Układ strony, rozpoznawanie tekstu, struktura tabel |
| Docling: CodeFormula | Rozpoznawanie wzorów matematycznych (LaTeX) |
| Docling: Picture Classifier | Klasyfikacja ilustracji |
| Docling: model opisu ilustracji (domyślny preset biblioteki) | Tekstowy opis obrazów |
| Docling: Granite Vision / model ekstrakcji wykresów | Odczyt danych z obsługiwanych wykresów |
| `BAAI/bge-m3` | Lokalne embeddingi fragmentów i zapytań |
| `gemini-3.8-flash` (zmienna `GEMINI_MODEL`) | Generowanie ćwiczeń przez API Google; nie pobiera się go lokalnie |

Dokładne warianty modeli Doclinga wynikają z domyślnych opcji zainstalowanej wersji biblioteki (`docling==2.153.0` w lockfile), a nie z jawnie zapisanych identyfikatorów repozytoriów w kodzie.

### 3.1. Jednorazowe pobranie wszystkich lokalnych modeli

Wykonaj jednorazowo przy włączonym internecie, po instalacji środowiska. Polecenia pobierania jawnie wskazują katalogi modeli, ponieważ zewnętrzny CLI Doclinga nie importuje konfiguracji projektu. Przy normalnym uruchamianiu programu nie trzeba wykonywać żadnych poleceń `export`.

```bash
export HF_HOME="$PWD/models/huggingface"
export DOCLING_ARTIFACTS_PATH="$PWD/models/docling"
mkdir -p "$HF_HOME" "$DOCLING_ARTIFACTS_PATH"
unset HF_HUB_OFFLINE TRANSFORMERS_OFFLINE UV_OFFLINE

uv run --no-offline --no-sync docling-tools models download --all --output-dir "$DOCLING_ARTIFACTS_PATH" && \
uv run --no-offline --no-sync docling-tools models download rapidocr --rapidocr-backend-lang onnxruntime:pl --output-dir "$DOCLING_ARTIFACTS_PATH" && \
uv run --no-offline --no-sync python -c "from sentence_transformers import SentenceTransformer; SentenceTransformer('BAAI/bge-m3', device='cpu')"
```

`--all` pobiera wszystkie modele dokumentowe udostępniane przez narzędzie Doclinga, w tym modele nieużywane przez ten projekt (nie są potrzebne modele audio). Dodatkowe polecenie przygotowuje polski OCR dla backendu ONNX, ponieważ kod ustawia `iso:pl`, a domyślny zestaw pobierania OCR nie musi obejmować polskiego. Kod nie wymusza konkretnego silnika OCR, więc na różnych komputerach automatyczny wybór silnika może się różnić. Jeśli wybrany zostanie EasyOCR, pobierz również jego polski zestaw:

```bash
uv run --no-offline --no-sync docling-tools models download easyocr --easyocr-lang pl --output-dir "$DOCLING_ARTIFACTS_PATH"
```

Jeżeli zainstalowany CLI nie akceptuje jakiejś opcji, sprawdź `uv run --no-offline --no-sync docling-tools models download --help`. BGE-M3 pobieramy poprzez `SentenceTransformer`, aby przygotować ten sam format cache, z którego korzysta `HuggingFaceEmbeddings`. W kodzie `local_files_only=True` oznacza, że bez wcześniej pobranego BGE-M3 program nie wystartuje poprawnie.


## 4. Budowa indeksu w trybie offline

1. Zakończ instalację środowiska i pobieranie modeli z poprzednich sekcji.
2. Utwórz katalogi i dodaj co najmniej jeden podręcznik PDF lub TXT do `books/`. Podkatalogi są przeszukiwane rekurencyjnie.

```bash
mkdir -p books user_materials
```

3. Uruchom indeksowanie z głównego katalogu projektu:

```bash
uv run python -m exercisemaker.build_index
```

Tryb offline jest ustawiony na stałe. Na początku `build_index.py`, przed importami bibliotek AI:

```python
import os

os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"
```

W `pyproject.toml`:

```toml
[tool.uv]
exclude-dependencies = ["onnxruntime"]
offline = true
```

Dzięki temu uv domyślnie nie korzysta z sieci, a proces indeksowania i jego podprocesy używają lokalnych modeli Hugging Face. Docling ma dodatkowo wyłączone usługi zdalne (`enable_remote_services=False`), a BGE-M3 korzysta z `local_files_only=True`. Nie trzeba podawać flagi `--offline`. Ustawienie uv dotyczy całego projektu, dlatego pierwsza instalacja i pobieranie modeli wymagają `--no-offline`, jak w poprzednich sekcjach. `uv run` nadal może synchronizować środowisko z lokalnego cache; opcjonalne `--no-sync` pomija tę czynność (przy instalacji wyłącznie z req.txt należy go zachować lub używać aktywnego `python`). Nie jest to systemowa blokada wszystkich połączeń: pełną izolację sieciową można zapewnić przez odłączenie internetu lub reguły systemowe.

Na CPU można wymusić urządzenia bez zmiany `.env`:

```bash
EXERCISE_DOCLING_DEVICE=cpu EXERCISE_EMBEDDING_DEVICE=cpu uv run python -m exercisemaker.build_index
```

Pierwszy test offline najlepiej wykonać z niewielkim PDF zawierającym polski tekst (także skan), wzory, tabelę i wykres oraz z plikiem TXT. Dokument z samym tekstem nie przetestuje wszystkich modeli, ponieważ niepotrzebne etapy są pomijane. Niekompletny zestaw artefaktów trzeba uzupełnić online przed właściwą pracą offline. Polecenie pobrania modeli jest oparte na CLI Doclinga, ale cały przebieg na docelowym sprzęcie wymaga sprawdzenia.

### Co dokładnie robi `build_index`?

1. Wyszukuje wszystkie PDF i TXT w `books/`.
2. Najpierw konwertuje wszystkie PDF za pomocą Doclinga. Wykorzystuje gotowe wyniki konwersji, jeśli cache jest poprawny.
3. Dopiero potem ładuje BGE-M3 (aby nie trzymać jednocześnie modeli Doclinga i embeddingów w pamięci GPU).
4. Czyta treść stron z cache, wczytuje TXT i dzieli tekst na fragmenty o docelowej długości 1500 znaków, z nakładaniem 200 znaków.
5. Tworzy identyfikator fragmentu (SHA-256 metadanych i treści); wylicza embeddingi tylko dla nowych fragmentów. Indeks zapisuje partiami po maks. 64 fragmenty; domyślna partia inferencji embeddingów to 8.
6. Po zakończeniu usuwa z indeksu nieaktualne fragmenty i zapisuje bazę do `vector_store/books_index_bge_m3.json`.

### Kiedy uruchamiać ponownie?

Po dodaniu, zmianie lub usunięciu książki uruchom to samo polecenie. Indeksowanie jest przyrostowe; po przerwaniu można je ponowić, a zapisane fragmenty i ukończone etapy Doclinga zostaną wykorzystane ponownie, jeżeli cache jest ważny. Nie uruchamiaj równolegle dwóch procesów budujących ten sam indeks.

Jeżeli zmienisz model embeddingowy, konfigurację konwersji lub potrzebujesz pełnej przebudowy, wykonaj kopię indeksu i usuń/odłóż nieaktualny plik JSON. W razie potrzeby wymuś ponowną konwersję PDF (patrz sekcja 8). Zmiana ustawień Doclinga w kodzie nie jest automatycznie uwzględniana w kluczu cache; warto wtedy zwiększyć `CACHE_VERSION` lub odłożyć stary cache.

## 5. Normalne uruchomienie programu (`main.py`)

Po utworzeniu indeksu i skonfigurowaniu klucza Gemini uruchom:

```bash
uv run python -m exercisemaker.main
```

Domyślnie program wygeneruje 5 zadań (mieszanka pamięciowych i umiejętnościowych) na temat „Funkcja trygonometryczna”. Przykład z własnym tematem:

```bash
uv run python -m exercisemaker.main --temat "Funkcja kwadratowa" --liczba-zadan 10
uv run python -m exercisemaker.main --temat "Ciągi arytmetyczne" --typ umiejetnosciowe --poziom "liceum - zakres rozszerzony"
```

Wszystkie własne materiały użytkownik umieszcza w `user_materials/` jako PDF lub TXT. Program sam je odczytuje, przetwarza i uwzględnia podczas wyszukiwania RAG. Nie trzeba przygotowywać osobnych obrazów ani podawać dodatkowej flagi.

| Argument | Znaczenie |
| --- | --- |
| `--temat` | Temat zadań; domyślnie `Funkcja trygonometryczna` |
| `--liczba-zadan` | Dodatnia liczba zadań; domyślnie 5 |
| `--typ` | `pamieciowe` (definicje, wzory, własności), `umiejetnosciowe` (obliczenia, rozumowanie) lub `mieszane` (domyślnie) |
| `--poziom` | Poziom trudności; domyślnie `liceum - zakres podstawowy` |
| `--rodzaj` | Rodzaj zadań; domyślnie `zadania otwarte` |
| `--wskazowki` | Dodatkowe instrukcje dla modelu |
| `--bez-odpowiedzi` | Nie tworzy `klucz.pdf` |
| `--bez-weryfikacji` | Nie sprawdza odpowiedzi w SymPy i nie poprawia błędnych zadań |
| `--output-dir` | Katalog na wyniki; domyślnie `output/` |
| `--help` | Wyświetla dostępne argumenty |

Każde uruchomienie tworzy nowy folder `output/<data>_<temat>/` (nic nie jest nadpisywane):

- `zadania.pdf` — arkusz dla ucznia: treści zadań i punktacja, bez odpowiedzi,
- `klucz.pdf` — dla nauczyciela: odpowiedź, rozwiązanie krok po kroku, typ zadania i źródło,
- `zestaw.json` — surowy wynik z konfiguracją (do ponownego wygenerowania PDF lub historii w aplikacji).

Gemini musi zwrócić poprawny JSON z dokładnie żądaną liczbą zadań (wymusza to schemat odpowiedzi). Jeśli odpowiedź jest pusta, niepoprawna albo serwer zgłosi chwilowy błąd, program ponawia zapytanie (do 3 prób).

### Weryfikacja odpowiedzi w SymPy

Do każdego zadania z obliczeniami Gemini dołącza sprawdzenia (`checks`) zapisane w składni SymPy:

| Rodzaj | Co sprawdza | Przykład |
| --- | --- | --- |
| `rownanie` | Czy podane rozwiązania to wszystkie rozwiązania rzeczywiste równania | `x**2 + x - 6 = 0`, oczekiwane `2`, `-3` |
| `wartosc` | Czy wyrażenie ma podaną wartość (także: czy odpowiedź spełnia warunek z treści) | `-2*3**2 + 12*3 + 14` = `32` |
| `tozsamosc` | Czy dwie postacie wyrażenia są równoważne | `x**2 - 4*x - 5` ≡ `(x + 1)*(x - 5)` |

Program przelicza je niezależnie od modelu (`verifier.py`). Zadania z niezgodnością wracają do Gemini z opisem błędu, np. „SymPy: rozwiązania to {-3, 2}, a w kluczu {3}” (maks. 2 rundy poprawek; poprawne zadania nie są wysyłane ponownie). W `klucz.pdf` każde zadanie dostaje oznaczenie:

- **✓ Wynik sprawdzony automatycznie (SymPy)**,
- **⚠ Weryfikacja wykazała niezgodność – sprawdź ręcznie** (błąd pozostał po poprawkach),
- **? Nie udało się sprawdzić automatycznie** (np. nieskończenie wiele rozwiązań, niepoprawne wyrażenie),
- brak oznaczenia — zadania bez obliczeń (definicje, dowody, prawda/fałsz).

Ograniczenie: SymPy sprawdza obliczenia, a nie to, czy model poprawnie przepisał treść zadania na wyrażenie. Wyrażenia od modelu są traktowane jako niezaufane: dozwolone są tylko określone znaki i nazwy funkcji, a obliczenia działają w osobnym procesie z limitem 5 s.

Obrazy stron są dołączane automatycznie: program renderuje do 5 unikalnych stron PDF wybranych przez RAG (łącznie do 8 MiB), zarówno z `books/`, jak i `user_materials/`. TXT nie ma obrazów stron. Obrazy pomagają Gemini interpretować wykresy, wzory i rysunki, ale nie są wstawiane do wynikowego PDF. Zadania mają być samodzielne. W `main.py` konfiguracja używa `include_images=True`, a argument `--with-images` został przewidziany do usunięcia.

**Ważne:** `main` używa chmurowego Gemini, więc nie działa w pełni offline. Wyszukiwanie i embeddingi są lokalne, ale wybrane fragmenty materiałów, a także dostępne obrazy wybranych stron PDF, są wysyłane do API Google. Używaj materiałów, które masz prawo tak przetwarzać, i sprawdzaj poprawność zadań przed wykorzystaniem.

## 6. Struktura katalogów i plików

```text
exercisemaker/                        # główny katalog projektu
├── README.md
├── req.txt
├── pyproject.toml
├── uv.lock
├── .env                              # lokalna konfiguracja i klucz API
├── .venv/                            # środowisko Pythona
├── models/                           # domyślna lokalizacja modeli
│   ├── docling/
│   └── huggingface/
├── books/                            # źródłowe podręczniki PDF/TXT
├── user_materials/                   # materiały dla bieżącego uruchomienia
├── docling_results/                  # wygenerowane wyniki konwersji PDF
├── vector_store/
│   └── books_index_bge_m3.json         # trwała baza wiedzy
├── output/
│   └── <data>_<temat>/               # zadania.pdf, klucz.pdf, zestaw.json
└── src/
    └── exercisemaker/
        ├── __init__.py                # inicjalizacja konfiguracji
        ├── main.py
        ├── build_index.py
        ├── docling_all.py
        ├── docling_stage.py
        ├── pdf_reader.py
        ├── embeddings.py
        ├── material_retriever.py
        ├── promp_builder.py
        ├── exercise_maker.py
        ├── gemini_client.py
        ├── pdf_writer.py
        ├── verifier.py
        ├── inspect_index.py
        └── settings.py
```

Drzewo odtworzono na podstawie importów i ścieżek w przekazanym kodzie. Katalogi danych, `.env`, `__init__.py` i modele nie były częścią przekazanych plików; pokazano ich przewidywane lub zalecane położenie. Pisownia `promp_builder.py` jest celowa — taka nazwa występuje w importach.

### Za co odpowiada każdy plik źródłowy?

| Plik | Odpowiedzialność |
| --- | --- |
| `main.py` | Punkt wejścia programu. Czyta argumenty i `.env`, sprawdza indeks, wczytuje materiały użytkownika, konfiguruje serwis RAG i zapisuje ćwiczenia do PDF. |
| `build_index.py` | Buduje i aktualizuje trwały indeks podręczników. Najpierw konwertuje PDF, następnie liczy nowe embeddingi, usuwa nieaktualne wpisy i zapisuje bazę atomowo. |
| `docling_all.py` | Zarządza konwersją PDF, cache, checkpointami i uruchamianiem osobnych procesów dla każdego etapu. Eksportuje Markdown, JSON, CSV i PNG. Zawiera również konfigurację ścieżek bibliotek CUDA na Linuxie. |
| `docling_stage.py` | Worker uruchamiany przez `docling_all.py`. Wykonuje jeden etap: `base` (OCR, układ, tabele), `formula` (wzory), `classification` (klasyfikacja ilustracji), `description` (opisy), `chart` (dane z wykresów). Proces kończy się po każdym etapie, aby zwolnić zasoby. |
| `pdf_reader.py` | Czyta strony Markdown z cache Doclinga i pliki TXT, tworzy obiekty LangChain `Document` z metadanymi i dzieli je na fragmenty. |
| `embeddings.py` | Ładuje lokalny model BGE-M3 przez `HuggingFaceEmbeddings`, wybiera urządzenie i wielkość partii. Normalizuje embeddingi. |
| `material_retriever.py` | Wyszukuje pasujące fragmenty z indeksu metodą MMR (równowaga między trafnością i różnorodnością), formatuje tekst ze źródłami, automatycznie renderuje wybrane oryginalne strony PDF za pomocą PyMuPDF. |
| `promp_builder.py` | Definiuje `GenerationConfig`, `Exercise`, `ExerciseSet` oraz `PromptBuilder`. Buduje instrukcję dla Gemini zawierającą temat, liczbę zadań, poziom, wymagania i materiały. |
| `exercise_maker.py` | Koordynuje generowanie: wyszukiwanie kontekstu, automatyczne obrazy stron PDF, budowa promptu, wywołanie LLM. Sprawdza liczbę zadań, ponawia zapytania, uruchamia weryfikację SymPy i poprawki błędnych zadań. |
| `gemini_client.py` | Komunikuje się z Gemini przez Google Gen AI SDK. Wymusza odpowiedź zgodną ze schematem JSON i zamienia ją na obiekty `ExerciseSet` i `Exercise`. Model ustawia zmienna `GEMINI_MODEL` (domyślnie `gemini-3.8-flash`). |
| `pdf_writer.py` | Tworzy PDF A4 przy użyciu ReportLab i czcionki DejaVu. Tworzy `zadania.pdf` (dla ucznia) oraz `klucz.pdf` (odpowiedzi, rozwiązania krok po kroku, status weryfikacji, źródła). |
| `verifier.py` | Bezpiecznie parsuje wyrażenia od modelu i sprawdza wyniki w SymPy (równania, wartości, tożsamości) w osobnym procesie z limitem czasu. |
| `inspect_index.py` | Proste narzędzie diagnostyczne do wyszukiwania fraz w tekstach zapisanych w JSON indeksu; nie wykonuje wyszukiwania semantycznego i nie ładuje modelu. |
| `settings.py` | Definiuje ścieżki do katalogów projektu, indeksu i lokalnych modeli. `get_material_paths()` rekurencyjnie znajduje pliki PDF/TXT. |
| `__init__.py` | Inicjalizuje konfigurację ścieżek przed importami bibliotek AI; pozostała zawartość nie była dostępna do analizy. |

Pliki konfiguracyjne: `pyproject.toml` opisuje projekt, wymagania i system budowania; `uv.lock` utrwala rozwiązane wersje zależności; `req.txt` jest eksportem tych zależności do formatu requirements.

## 7. Co przechowują katalogi danych?

### `books/` — baza źródłowa

Oryginalne podręczniki i inne materiały wiedzy w formacie PDF lub TXT (TXT w UTF-8, dopuszczalny BOM). Można grupować je w podkatalogach. Budowa indeksu korzysta właśnie z tego folderu. Oryginały zachowaj także po indeksowaniu — są potrzebne m.in. do renderowania obrazów stron automatycznie podczas generowania.

### `docling_results/` — cache konwersji dokumentów

Przechowuje wyniki przetwarzania PDF zarówno z `books/`, jak i `user_materials/`, a także wynik samodzielnego uruchomienia `docling_all.py`. Dla każdego PDF powstaje osobny katalog, np.:

```text
docling_results/
└── matematyka-<hash>/
    ├── manifest.json
    ├── document.json
    ├── pages/
    │   ├── page_0001.md
    │   └── page_0002.md
    ├── tables/
    │   └── table_001.csv
    ├── pictures/
    │   └── picture_0001.png
    └── stages/                       # tylko podczas niedokończonej konwersji
        └── 02_formula.json           # przykładowy checkpoint
```

- `manifest.json` — spis stron, tabel, ilustracji, źródła i wersji eksportu; zapisany na końcu konwersji.
- `document.json` — ustrukturyzowany dokument Docling, z metadanymi i osadzonymi ilustracjami, ale bez obrazów pełnych stron.
- `pages/*.md` — tekst każdej strony osobno, wraz z wyeksportowanymi wzorami, tabelami, adnotacjami i opisami, o ile zostały rozpoznane. To główne źródło tekstu dla RAG.
- `tables/*.csv` — wyeksportowane tabele; `pictures/*.png` — wyodrębnione ilustracje. Foldery/pliki zależą od zawartości dokumentu.
- `stages/` — checkpoint ostatniego ukończonego etapu, umożliwiający wznowienie. Usuwany po udanym eksporcie.

Nazwa katalogu zależy od pełnej ścieżki PDF, jego zawartości, wersji cache i wersji Docling/Docling Core. Dlatego przeniesienie projektu na inną ścieżkę lub zmianę wersji bibliotek może spowodować ponowną konwersję. Cache nie jest bazą embeddingów ani katalogiem wag modeli. Można go odtworzyć z oryginałów, ale jest to kosztowne czasowo.

### `vector_store/` — trwała baza wiedzy RAG

`books_index_bge_m3.json` to zapis obiektu LangChain `InMemoryVectorStore`. Zawiera identyfikatory fragmentów, embeddingi (wektory liczbowe), tekst oraz metadane, np. ścieżkę do oryginału, numer strony i pozycję fragmentu. W czasie pracy indeks ładowany jest do RAM. Nie jest to osobny serwer bazodanowy, FAISS ani Chroma.

Numer strony w metadanych PDF jest liczony od zera, natomiast etykieta przekazywana Gemini od jedynki. Ścieżki źródłowe są bezwzględne; po przeniesieniu projektu na inny komputer najlepiej zbudować indeks ponownie, aby wskazywał lokalne pliki. Stare ścieżki mogą uniemożliwić renderowanie stron.

### `user_materials/` — dodatkowe materiały użytkownika

Tutaj użytkownik umieszcza wszystkie swoje dodatkowe materiały PDF/TXT, np. notatki z lekcji. Folder może być pusty, jeśli wystarczą podręczniki. `main.py` konwertuje je w razie potrzeby, liczy embeddingi i dołącza do indeksu w pamięci tylko na czas danego uruchomienia. Nie zapisuje ich do trwałego indeksu podręczników; cache konwersji PDF pozostaje jednak na dysku w `docling_results/`.

### `output/` i `models/`

`output/` zawiera foldery z wygenerowanymi zestawami (arkusz, klucz, JSON). Powstaje automatycznie. `models/` to domyślny katalog pobranych wag i artefaktów AI; nie należy mylić go z cache wyników Doclinga.

## 8. Przydatne polecenia deweloperskie

Testy (nie wymagają GPU, modeli ani klucza Gemini):

```bash
uv run pytest
```

Sprawdzenie, czy konkretna fraza znajduje się w zapisanym indeksie:

```bash
uv run --no-sync python -m exercisemaker.inspect_index "kwadratowa"
```

Konwersja pojedynczego dokumentu bez budowy indeksu i bez Gemini:

```bash
uv run --no-sync python -m exercisemaker.docling_all books/matematyka.pdf
```

Wymuszenie konwersji od początku:

```bash
uv run --no-sync python -m exercisemaker.docling_all books/matematyka.pdf --force
```

Podmień ścieżkę na istniejący PDF. W przypadku samodzielnego uruchomienia `docling_all` ustaw urządzenie przez zmienną środowiskową, jeśli potrzebujesz innego niż domyślne (moduł nie wczytuje `.env`). Ścieżki modeli są inicjalizowane automatycznie. Poszczególnych etapów `docling_stage` nie należy uruchamiać równolegle.

## 9. Dodatkowa konfiguracja

| Zmienna środowiskowa | Działanie |
| --- | --- |
| `GEMINI_API_KEY` | Klucz Google Gemini |
| `DOCLING_ARTIFACTS_PATH` | Katalog pobranych modeli Doclinga; domyślnie `models/docling/` |
| `HF_HOME` | Główny cache Hugging Face; domyślnie `models/huggingface/` |
| `EXERCISE_DOCLING_DEVICE` | Urządzenie dla etapów Doclinga; domyślnie `cuda` |
| `EXERCISE_BASE_DEVICE`, `EXERCISE_FORMULA_DEVICE`, `EXERCISE_CLASSIFICATION_DEVICE`, `EXERCISE_DESCRIPTION_DEVICE`, `EXERCISE_CHART_DEVICE` | Nadpisanie urządzenia konkretnego etapu, np. `EXERCISE_CHART_DEVICE=cpu` |
| `EXERCISE_EMBEDDING_DEVICE` | Urządzenie BGE-M3; automatyczny wybór CUDA/CPU, jeśli nie podano |
| `EXERCISE_EMBEDDING_BATCH` | Liczba fragmentów w partii inferencji; domyślnie 8, wartość dodatnia |
| `EXERCISE_FONT` | Ścieżka do pliku TTF. Domyślnie `/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf` |
| `HF_HUB_OFFLINE`, `TRANSFORMERS_OFFLINE` | Automatycznie ustawiane na `1` w `build_index.py` |

## 10. Najczęstsze problemy i uwagi dla dewelopera

| Problem | Co sprawdzić |
| --- | --- |
| `ModuleNotFoundError: exercisemaker` | Strukturę `src/exercisemaker/`, `__init__.py` i instalację projektu przez uv lub `PYTHONPATH` przy instalacji z req.txt. |
| `RAG nie istnieje` | Uruchom `build_index` i sprawdź plik JSON w `vector_store/`. |
| `Brak podręczników w books/` | Dodaj obsługiwane pliki PDF/TXT do właściwego katalogu. |
| BGE-M3 nie znaleziony lokalnie | Pobierz go online i użyj tego samego `HF_HOME`. |
| Brak modelu Docling/OCR | Sprawdź `DOCLING_ARTIFACTS_PATH`, kompletność pobrania i model języka polskiego; wykonaj test na skanie i dokumencie z wykresami. |
| `CUDA niedostępna` / brak bibliotek CUDA | Sprawdź sterownik i wersje PyTorch/ONNX. Ustaw urządzenia na CPU, jeśli środowisko to obsługuje. |
| Brak pamięci GPU (OOM) | Zmniejsz `EXERCISE_EMBEDDING_BATCH`, przenieś kosztowny etap Doclinga na CPU, nie uruchamiaj konwersji równolegle. |
| Błąd klucza Gemini, limit API lub model niedostępny | Sprawdź klucz, dostęp do sieci, limity i dostępność modelu z `GEMINI_MODEL`. Błąd 404 „no longer available” oznacza wycofany model — wpisz nowszy w `.env`. |
| Gemini zwrócił inną liczbę zadań | Serwis celowo zgłasza błąd; ponów próbę lub zmniejsz liczbę zadań. |
| PDF nie zapisuje się z powodu fontu | Zainstaluj DejaVu Sans lub ustaw `EXERCISE_FONT` na istniejący plik TTF. |

### Co warto wiedzieć podczas dalszego rozwoju?

- Wyszukiwanie w `main.py` zwraca do 15 fragmentów metodą MMR (pula kandydatów co najmniej 40). RAG nie gwarantuje znalezienia całej istotnej treści ani poprawności wygenerowanych zadań.
- Kod sprawdza liczbę zadań i strukturę odpowiedzi, lecz nie weryfikuje merytorycznie rozwiązań, źródeł ani unikalności ćwiczeń. Wzory, OCR i wykresy mogą zostać rozpoznane błędnie.
- Zapis całego indeksu JSON i ładowanie do RAM są wygodne dla mniejszych zbiorów; przy dużej liczbie książek warto rozważyć trwały magazyn wektorów.
- W `pyproject.toml` komenda konsolowa `exercisemaker` wskazuje `exercisemaker:main`. Bez zawartości `__init__.py` nie można potwierdzić, czy jest prawidłowa; dlatego instrukcja używa pewniejszej ścieżki `python -m exercisemaker.main`. Można rozważyć zmianę entry pointu na `exercisemaker.main:main`.
- Docling korzysta częściowo z wewnętrznych API biblioteki, więc aktualizacje zależności mogą wymagać zmian w kodzie. Zalecane jest użycie przekazanego lockfile.

Przykładowe wpisy do `.gitignore` (jeśli projekt nie ma jeszcze odpowiednich reguł):

```gitignore
.env
.venv/
__pycache__/
*.py[cod]
models/
docling_results/
vector_store/
output/
user_materials/
books/
```

`books/` wyklucz, jeśli podręczniki nie mogą być publicznie udostępniane lub są zbyt duże; można wersjonować małe, własne materiały testowe. `README.md`, `req.txt`, kod źródłowy, `pyproject.toml` i `uv.lock` warto przechowywać w repozytorium.

---

Dokumentację opracowano na podstawie przekazanych plików źródłowych, `pyproject.toml` oraz `uv.lock`. Eksport `req.txt` został wykonany z lockfile; instalacja wszystkich zależności, pobranie wag, konwersja PDF na GPU/CPU i rzeczywiste wywołanie Gemini nie zostały wykonane podczas przygotowania tej instrukcji. Nie przekazano książek, cache, klucza API ani pełnego drzewa repozytorium. Przed pierwszą pracą całkowicie offline wykonaj opisany test na docelowym komputerze.
