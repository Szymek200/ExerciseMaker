Struktura plikow

ExerciseMaker/
├── .env                            # klucz Gemini API
├── pyproject.toml                  # zależności projektu
├── uv.lock                         # ustalone wersje zależności
├── .venv/                          # środowisko Python
├── books/                          # stała baza materiałów PDF/TXT
├── user_materials/                 # dodatkowe materiały PDF/TXT - wrzucane przez uzytkownika
├── docling_results/                # cache konwersji PDF
│   └── nazwa-podrecznika-hash/
│       ├── document.json           # struktura dokumentu i obrazy ilustracji
│       ├── manifest.json           # wykaz zapisanych artefaktów
│       ├── pages/                  # Markdown poszczególnych stron
│       ├── pictures/               # obrazy ilustracji i wykresów
│       └── tables/                 # tabele CSV
├── vector_store/
│   └── books_index_bge_m3.json      # indeks wektorowy RAG
├── output/
│   └── zadania.pdf                  # wygenerowane ćwiczenia
└── src/exercisemaker/
    ├── docling_all.py
    ├── docling_stage.py
    ├── build_index.py			#indeks wektorowy - tworzenie danych do RAG
    ├── embeddings.py
    ├── pdf_reader.py
    ├── material_retriever.py
    ├── gemini_client.py
    ├── exercise_maker.py
    ├── promp_builder.py
    ├── pdf_writer.py
    ├── inspect_index.py
    ├── settings.py
    └── main.py
    
    
Przygotowanie srodowiska
uv sync --locked

Wymagane biblioteki

docling docling-core onnxruntime torch sentence-transformers 
    langchain-huggingface langchain-core langchain-text-splitters 
    google-genai python-dotenv reportlab pandas Pillow pymupdf

Pobieranie modeli
Docling:
HF_HUB_DISABLE_XET=1 uv run --no-sync docling-tools models download \
    layout \
    tableformer \
    code_formula \
    picture_classifier \
    smolvlm \
    granite_chart_extraction_v4 \
    rapidocr
    
Model embeddingowy:
HF_HUB_DISABLE_XET=1 uv run --no-sync python -c \
'from sentence_transformers import SentenceTransformer; SentenceTransformer("BAAI/bge-m3", device="cpu")'


Tworzenie/aktualizacja zalego RAG
HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 \
DOCLING_ARTIFACTS_PATH="$HOME/.cache/docling/models" \
uv run --offline --no-sync python -m exercisemaker.build_index


Wywolywanie programu
HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 \
DOCLING_ARTIFACTS_PATH="$HOME/.cache/docling/models" \
uv run --offline --no-sync python -m exercisemaker.main \
    --temat "Funkcja kwadratowa" \
    --liczba-zadan 5

Z analiza wykresow i ilustracji
HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 \
DOCLING_ARTIFACTS_PATH="$HOME/.cache/docling/models" \
uv run --offline --no-sync python -m exercisemaker.main \
    --temat "Odczytywanie miejsc zerowych z wykresu funkcji kwadratowej" \
    --liczba-zadan 8 \
    --with-images

