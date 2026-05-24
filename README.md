# BME TVSZ Local RAG

Lokalisan futtathato RAG (Retrieval-Augmented Generation) chatbot a BME
Tanulmanyi es Vizsgaszabalyzat (TVSZ) PDF alapjan.

A rendszer:

1. beolvassa a lokalis TVSZ PDF-et,
2. strukturalt JSON-t keszit belole,
3. kisebb, szemantikus chunkokra bontja,
4. embeddingeket keszit es ChromaDB vektortarba indexeli,
5. Streamlit webes chatfeluleten fogad kerdest,
6. relevans TVSZ reszleteket keres vissza,
7. a kontextust es a kerdest lokalis Ollama LLM-nek adja at,
8. megjeleniti a valaszt, a forrasokat es a generalt valasz teljesitmenyet.

## Projekt struktura

- `app.py`: Streamlit webes chatbot
- `prepare_data.py`: PDF/JSON/chunk/index elokeszites, csak ha szukseges
- `run_parser.py`: PDF -> `data/bme_tvsz.json`
- `chunk_sections.py`: strukturalt JSON -> `data/bme_tvsz_chunks.json`
- `build_vectorstore.py`: chunkok -> `data/chroma_db` (ChromaDB)
- `local_rag.py`: RAG pipeline (retrieval + Ollama valasz)
- `diagrams/pipeline.puml`: architektura es adatfolyam PlantUML forrasa
- `uml.png`: renderelt architektura diagram

## Architektura

![BME TVSZ RAG architektura](uml.png)

## Kovetelmenyek

- Python 3.10+
- Telepitett es futo Ollama, vagy Docker Compose
- TVSZ PDF alapertelmezett helye: `data/bme_tvsz.pdf`

Fuggosegek: lasd `requirements.txt`.

## Konfiguracio

Az alapertelmezett ertekek mukodnek a repo jelenlegi strukturajaval.
Szukseg eseten ezekkel az environment valtozokkal irhatok felul:

- `TVSZ_PDF_PATH`: TVSZ PDF utvonala, alapertelmezes: `data/bme_tvsz.pdf`
- `TVSZ_JSON_PATH`: parse-olt JSON, alapertelmezes: `data/bme_tvsz.json`
- `TVSZ_CHUNKS_PATH`: chunk JSON, alapertelmezes: `data/bme_tvsz_chunks.json`
- `CHROMA_DB_PATH`: ChromaDB konyvtar, alapertelmezes: `data/chroma_db`
- `OLLAMA_HOST`: Ollama API cime, Dockerben alapertelmezes: `http://host.docker.internal:11434`
- `OLLAMA_MODEL`: lokalis LLM modell, alapertelmezes: `qwen2.5:7b`
- `EMBEDDING_MODEL`: embedding modell, alapertelmezes: `intfloat/multilingual-e5-base`
- `RAG_OFFLINE_MODE`: `1` eseten csak lokalisan cache-elt embedding modellt hasznal

## Lokalis futtatas Pythonbol

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
ollama pull qwen2.5:7b
```

Adatok elokeszitese:

```powershell
python prepare_data.py
```

Webes chatbot inditasa:

```powershell
streamlit run app.py
```

Ezutan nyisd meg a Streamlit altal kiirt helyi URL-t.

## Docker futtatas

Alapertelmezes szerint a Dockerben futo Streamlit app a Macen futo Ollama
szolgaltatast hasznalja. Eloszor ellenorizd, hogy az Ollama fut es a modell
megvan:

```powershell
ollama list
```

Inditas:

```powershell
docker compose up --build
```

Az app a `http://localhost:8501` cimen erheto el.

Megjegyzesek:

- A `docker-compose.yml` nem indit kulon Ollama kontenert.
- Az app a `host.docker.internal:11434` cimen eri el a Macen futo Ollamat.
- Az elso futas letoltheti az embedding modellt, ha meg nincs cache-ben.
- A `./data` mappa be van csatolva az app kontenerbe, ezert a lokalis PDF es ChromaDB megmarad.

- Ha mas Ollama modellt szeretnel hasznalni:

```powershell
$env:OLLAMA_MODEL="llama3.2:3b"
docker compose up --build
```

## Teljes adatpipeline kezzel

PDF parse-olas:

```powershell
python run_parser.py
```

Chunkolas:

```powershell
python chunk_sections.py
```

Vektoradatbazis epites:

```powershell
python build_vectorstore.py
```

Terminalos RAG teszt:

```powershell
python local_rag.py
```

## Pelda kerdes a RAG flow tesztelesere

A Streamlit chatbe vagy a terminalos modba ird be:

```text
Milyen hataridoig vonhato vissza az oszi felevre tett aktiv bejelentkezes?
```

A valasznak a visszakeresett TVSZ kontextusra kell hivatkoznia, es a Streamlit
feluleten a forrasok mellett meg kell jelennie a valaszido/teljesitmeny sornak is.

## Teljesitmenymeres

- Streamlit: minden asszisztens valasz alatt megjelenik a valaszido, es ha az
  Ollama streaming valasz tartalmazza, a generalt tokenek szama es tok/sec.
- Terminal: `local_rag.py` es `test_tokens_per_sec.py` kiirja az Ollama metrikait.

## Ollama modell ellenorzese

A kod az `OLLAMA_HOST` altal megadott Ollama szerveren listazza a modelleket.
Az `OLLAMA_MODEL` ertekhez tartozo modellt csak akkor pullolja, ha ott meg nincs
letoltve. Docker Compose alatt az alapertelmezett `OLLAMA_HOST` a Macen futo
Ollamara mutat, igy a korabban letoltott host modelleket hasznalja.

## Gyakori hibak

- `data/bme_tvsz.pdf` nem talalhato:
  - Tedd a PDF-et erre az utvonalra, vagy allitsd be a `TVSZ_PDF_PATH` valtozot.
- Ollama nem elerheto:
  - Lokalis futtatasnal inditsd el: `ollama serve`.
  - Dockerrel hasznald a `docker compose up --build` parancsot.
- Hianyzik az Ollama modell:
  - Futtasd: `ollama pull qwen2.5:7b`, vagy allits mas `OLLAMA_MODEL` erteket.
- Lassu elso futas:
  - Az elso futas modellletoltest es indexepitest vegezhet.

## Megjegyzes

A projekt BME TVSZ-re van specializalva. Mas dokumentumokhoz a parser regexeit,
a chunkolasi beallitasokat es a promptot erdemes kulon ellenorizni.
