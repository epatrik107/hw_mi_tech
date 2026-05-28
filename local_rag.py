"""
BME TVSZ – Lokális RAG pipeline.

Teljesen lokális, erőforráskímélő Retrieval-Augmented Generation pipeline
a BME Tanulmányi és Vizsgaszabályzat alapján.

Szükséges telepítések:
    pip install chromadb sentence-transformers ollama

Szükséges Ollama modell:
    ollama pull llama3.2:1b

Használat:
    python local_rag.py
"""

import json
import os
import re
import shutil
import subprocess
import sys
import time
import warnings
from typing import Any

# A nyilvánosan elérhető modelleknél szükségtelen az autentikáció –
# ezek az env var-ok és a warnings filter elnámítják a kapcsolódó figyelmeztetéseket.
os.environ.setdefault("HF_HUB_DISABLE_IMPLICIT_TOKEN", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
os.environ.setdefault("TRANSFORMERS_VERBOSITY", "error")
os.environ.setdefault("HF_HUB_VERBOSITY", "warning")
warnings.filterwarnings("ignore", message=".*unauthenticated.*", category=UserWarning)
warnings.filterwarnings("ignore", message=".*HF_TOKEN.*", category=UserWarning)

import chromadb
from chromadb.utils.embedding_functions import SentenceTransformerEmbeddingFunction
import ollama

# ── Beállítások ──────────────────────────────────────────────────────────
CHUNKS_PATH: str = os.environ.get("TVSZ_CHUNKS_PATH", os.path.join("data", "bme_tvsz_chunks.json"))
CHROMA_DB_PATH: str = os.environ.get("CHROMA_DB_PATH", os.path.join("data", "chroma_db"))
EMBEDDING_MODEL: str = os.environ.get("EMBEDDING_MODEL", "intfloat/multilingual-e5-base")
COLLECTION_NAME: str = os.environ.get("CHROMA_COLLECTION", "bme_tvsz")
LLM_MODEL: str = os.environ.get("OLLAMA_MODEL", "qwen2.5:7b")
TOP_K: int = int(os.environ.get("TOP_K", "6"))
BATCH_SIZE: int = int(os.environ.get("BATCH_SIZE", "100"))
NO_CONTEXT_ANSWER: str = "Erre vonatkozóan nem találok információt a TVSZ-ben."
NO_CONTEXT_PATTERN = re.compile(
    r"Erre\s+vonatkozóan\s+nem\s+találok\s+információt\s+a\s+TVSZ-ben\.?\s*(?:\[[^\]]+\]\s*)*",
    re.IGNORECASE,
)

SYSTEM_PROMPT: str = (
    "Te egy segítőkész asszisztens vagy, aki a BME Tanulmányi és Vizsgaszabályzata "
    "(TVSZ) alapján válaszol kérdésekre.\n"
    "Szabályok:\n"
    "1. CSAK a megadott kontextus alapján válaszolj magyarul!\n"
    "2. Ha a kontextusban megtalálható a konkrét szám/adat, azt pontosan írd le.\n"
    "3. Minden állítás után add meg a forrás §-t (pl. [147. §]).\n"
    "4. Ha a kontextus egyáltalán nem tartalmaz releváns információt a kérdéshez, "
    f"pontosan ezt az egy mondatot válaszold: '{NO_CONTEXT_ANSWER}'\n"
    "5. Ha a kontextus részleges választ ad, válaszolj csak a megtámasztott részekre. "
    "Ne írd le a fenti nem-találok-információt mondatot érdemi válasz mellett.\n"
    "6. Fogalmazz közvetlenül: először a választ írd le, utána a forrást szögletes "
    "zárójelben. Ne használj olyan töltelékmondatot, mint az 'Erre vonatkozóan'.\n"
    "7. Ne találj ki semmit, ne általánosíts!"
)


def clean_contradictory_fallback(answer: str) -> str:
    """
    Eltávolítja a fallback mondatot, ha a modell érdemi válasz mellé ragasztotta.

    A fallback önmagában továbbra is megmarad, mert az jelzi, hogy a retrieval
    kontextus nem tartalmazott elég információt a kérdéshez.
    """
    stripped = answer.strip()
    if stripped == NO_CONTEXT_ANSWER or NO_CONTEXT_PATTERN.fullmatch(stripped):
        return NO_CONTEXT_ANSWER

    cleaned = NO_CONTEXT_PATTERN.sub("", stripped).strip()
    if cleaned:
        return cleaned

    return stripped


# ── Ollama kapcsolat és modell ellenőrzése ───────────────────────────────
_OLLAMA_READY: bool = False


def ensure_ollama(model: str = LLM_MODEL, max_wait: int = 30) -> None:
    """
    Ellenőrzi, hogy az Ollama szerver elérhető-e.
    Ha nem fut, megpróbálja elindítani (``ollama serve``), majd vár
    legfeljebb *max_wait* másodpercig.  Végül ellenőrzi, hogy a kért
    modell letöltve van-e — ha nincs, automatikusan pull-olja.

    Raises:
        RuntimeError: Ha az Ollama nem indítható el, vagy a modell
            nem elérhető.
    """
    global _OLLAMA_READY
    if _OLLAMA_READY:
        return

    # ── 1. Fut-e már az Ollama? ──────────────────────────────────────
    if _ollama_is_reachable():
        print("Ollama szerver már fut.")
        _ensure_model(model)
        _OLLAMA_READY = True
        return

    if _uses_remote_ollama_host():
        print("  Várakozás a konfigurált Ollama szerverre...")
        deadline = time.time() + max_wait
        while time.time() < deadline:
            if _ollama_is_reachable():
                print("Ollama szerver elérhető.")
                _ensure_model(model)
                _OLLAMA_READY = True
                return
            time.sleep(1)

        raise RuntimeError(
            f"Az Ollama szerver nem elérhető az OLLAMA_HOST címen: {os.environ.get('OLLAMA_HOST')}\n"
            "Ellenőrizd, hogy az Ollama konténer vagy szolgáltatás fut-e."
        )

    # ── 2. Megpróbáljuk elindítani ───────────────────────────────────
    ollama_bin = _find_ollama_binary()
    if ollama_bin is None:
        raise RuntimeError(
            "Az 'ollama' parancs nem található a PATH-ban.\n"
            "Kérlek telepítsd: https://ollama.com/download\n"
            "Ha már telepítve van, indítsd újra a notebook kernelt,\n"
            "vagy indítsd el kézzel: ollama serve"
        )

    print("  Ollama szerver indítása (ollama serve)...")
    # Háttérben indítjuk; Windows-on DETACHED_PROCESS, egyébként start_new_session
    kwargs: dict[str, Any] = {
        "stdout": subprocess.DEVNULL,
        "stderr": subprocess.DEVNULL,
    }
    if sys.platform == "win32":
        DETACHED_PROCESS = 0x00000008
        kwargs["creationflags"] = DETACHED_PROCESS
    else:
        kwargs["start_new_session"] = True

    subprocess.Popen([ollama_bin, "serve"], **kwargs)

    # ── 3. Várakozás, amíg elérhető ─────────────────────────────────
    deadline = time.time() + max_wait
    while time.time() < deadline:
        if _ollama_is_reachable():
            print("Ollama szerver elindult.")
            _ensure_model(model)
            _OLLAMA_READY = True
            return
        time.sleep(1)

    raise RuntimeError(
        f"Az Ollama szerver nem indult el {max_wait} másodperc alatt.\n"
        "Próbáld meg kézzel: ollama serve"
    )


def _ollama_is_reachable() -> bool:
    """Gyors ping: meghívja az ``ollama.list()``-et."""
    try:
        ollama.list()
        return True
    except Exception:
        return False


def _uses_remote_ollama_host() -> bool:
    """Igaz, ha az Ollama nem helyi localhost címen van konfigurálva."""
    host = os.environ.get("OLLAMA_HOST", "").strip().lower()
    if not host:
        return False
    local_markers = ("localhost", "127.0.0.1", "0.0.0.0", "::1")
    return not any(marker in host for marker in local_markers)


def _find_ollama_binary() -> str | None:
    """
    Megkeresi az ``ollama`` binárist.

    Először a PATH-ban keres (``shutil.which``), majd ha nem találja,
    végignézi a tipikus telepítési útvonalakat (Windows / macOS / Linux).
    A notebook kernel PATH-ja gyakran elavult az installálás után.
    """
    found = shutil.which("ollama")
    if found:
        return found

    # Tipikus helyek – Windows
    candidates: list[str] = []
    local_app = os.environ.get("LOCALAPPDATA", "")
    if local_app:
        candidates.append(os.path.join(local_app, "Programs", "Ollama", "ollama.exe"))
    user_profile = os.environ.get("USERPROFILE", "")
    if user_profile:
        candidates.append(
            os.path.join(user_profile, "AppData", "Local", "Programs", "Ollama", "ollama.exe")
        )
    # Tipikus helyek – macOS / Linux
    candidates += [
        "/usr/local/bin/ollama",
        "/usr/bin/ollama",
        os.path.expanduser("~/.local/bin/ollama"),
    ]

    for path in candidates:
        if os.path.isfile(path):
            return path

    return None


def _ensure_model(model: str) -> None:
    """Ellenőrzi, hogy a modell letöltve van-e, ha nem, pull-olja."""
    installed = {m.model for m in ollama.list().models}
    # Az ollama.list() néha 'llama3.2:1b' formátumban, néha 'llama3.2:1b' + tag nélkül
    if model in installed:
        print(f"Modell '{model}' elérhető.")
        return

    # Próbáljuk tag nélkül is (pl. 'llama3.2:1b' vs 'llama3.2:1b-...')
    base_name = model.split(":")[0]
    if any(m.startswith(base_name) for m in installed):
        print(f"Modell '{model}' elérhető.")
        return

    print(f"Modell '{model}' letöltése (ollama pull)... Ez eltarthat pár percig.")
    ollama.pull(model)
    print(f"Modell '{model}' sikeresen letöltve.")


# ── Embedding függvény ───────────────────────────────────────────────────
def get_embedding_function() -> SentenceTransformerEmbeddingFunction:
    """Visszaadja a sentence-transformers embedding függvényt."""
    return SentenceTransformerEmbeddingFunction(model_name=EMBEDDING_MODEL)


# ── Vektoradatbázis inicializálása ───────────────────────────────────────
def init_vectorstore(
    chunks_path: str = CHUNKS_PATH,
    chroma_db_path: str = CHROMA_DB_PATH,
    collection_name: str = COLLECTION_NAME,
    batch_size: int = BATCH_SIZE,
    force_rebuild: bool = False,
) -> chromadb.Collection:
    """
    Inicializálja a ChromaDB vektoradatbázist.

    Ha a kollekció már tartalmaz adatot ÉS a chunk fájl nem újabb, nem tölti újra.
    Ha force_rebuild=True vagy a chunk fájl újabb az adatbázisnál, újraépíti.

    Returns:
        A ChromaDB kollekció objektum.
    """
    print("=" * 60)
    print("  BME TVSZ – Lokális RAG pipeline")
    print("=" * 60)

    # ── Ollama ellenőrzése (szerver + modell) ────────────────────────
    print(f"\n[0/3] Ollama ellenőrzése (modell: {LLM_MODEL})")
    ensure_ollama(model=LLM_MODEL)

    embedding_fn = get_embedding_function()

    print(f"\n[1/3] ChromaDB inicializálása: {chroma_db_path}")
    client = chromadb.PersistentClient(path=chroma_db_path)
    collection = client.get_or_create_collection(
        name=collection_name,
        embedding_function=embedding_fn,
        metadata={
            "hnsw:space": "cosine",
            "embedding_model": EMBEDDING_MODEL,
        },
    )

    existing_count: int = collection.count()
    collection_metadata = collection.metadata or {}
    stored_embedding_model = collection_metadata.get("embedding_model")
    embedding_mismatch = (
        stored_embedding_model is not None
        and stored_embedding_model != EMBEDDING_MODEL
    )
    embedding_unknown = existing_count > 0 and stored_embedding_model is None

    # Chunk fájl dátumának ellenőrzése
    db_sqlite = os.path.join(chroma_db_path, "chroma.sqlite3")
    chunks_newer = (
        os.path.exists(chunks_path)
        and os.path.exists(db_sqlite)
        and os.path.getmtime(chunks_path) > os.path.getmtime(db_sqlite)
    )

    if existing_count > 0 and not force_rebuild and not chunks_newer and not embedding_mismatch and not embedding_unknown:
        print(f"      Kollekció '{collection_name}' már tartalmaz {existing_count} dokumentumot.")
        print("      Feltöltés kihagyva.")
        return collection

    if existing_count > 0 and (force_rebuild or chunks_newer or embedding_mismatch or embedding_unknown):
        if force_rebuild:
            reason = "force_rebuild=True"
        elif chunks_newer:
            reason = "chunk fájl frissebb az adatbázisnál"
        elif embedding_mismatch:
            reason = (
                f"embedding modell eltérés (DB: {stored_embedding_model}, kód: {EMBEDDING_MODEL})"
            )
        else:
            reason = "embedding modell metaadat hiányzik (egyszeri újraépítés)"

        print(f"      Kollekció újraépítése ({reason})...")
        client.delete_collection(name=collection_name)
        collection = client.create_collection(
            name=collection_name,
            embedding_function=embedding_fn,
            metadata={
                "hnsw:space": "cosine",
                "embedding_model": EMBEDDING_MODEL,
            },
        )

    # ── Chunks beolvasása és feltöltése ──────────────────────────────
    print(f"\n[2/3] Chunks beolvasása: {chunks_path}")
    if not os.path.exists(chunks_path):
        print(f"HIBA: A fájl nem található: {chunks_path}")
        sys.exit(1)

    with open(chunks_path, "r", encoding="utf-8") as f:
        chunks: list[dict[str, Any]] = json.load(f)
    print(f"      Beolvasott chunk-ok száma: {len(chunks)}")

    ids: list[str] = []
    documents: list[str] = []
    metadatas: list[dict[str, str]] = []

    for i, chunk in enumerate(chunks):
        chunk_id = (
            f"rag_{i:04d}_"
            f"{chunk.get('section_id', 'unknown').replace(' ', '_').replace('.', '').replace('/', '-')}"
        )
        ids.append(chunk_id)
        documents.append(chunk["text"])
        metadatas.append({
            "chapter_id": chunk.get("chapter_id", ""),
            "section_id": chunk.get("section_id", ""),
            "chunk_index": chunk.get("chunk_index", 0),
        })

    total: int = len(ids)
    num_batches: int = (total + batch_size - 1) // batch_size
    print(f"\n[3/3] Dokumentumok feltöltése ({num_batches} batch, méret={batch_size})")

    start_time = time.time()
    for batch_idx in range(num_batches):
        start = batch_idx * batch_size
        end = min(start + batch_size, total)
        collection.add(
            ids=ids[start:end],
            documents=documents[start:end],
            metadatas=metadatas[start:end],
        )
        print(f"      Batch {batch_idx + 1}/{num_batches} kész  ({end}/{total})")

    elapsed = time.time() - start_time
    print(f"      Feltöltés kész: {elapsed:.1f} mp")

    return collection


# ── Retrieval: releváns chunk-ok keresése ────────────────────────────────
def retrieve(
    collection: chromadb.Collection,
    query: str,
    top_k: int = TOP_K,
) -> list[dict[str, Any]]:
    """
    Szemantikus keresés a vektoradatbázisban.

    Returns:
        A top_k legjobb találat listája, mindegyik tartalmazza
        a szöveget, metaadatokat és távolságot.
    """
    results = collection.query(
        query_texts=[query],
        n_results=top_k,
        include=["documents", "metadatas", "distances"],
    )

    hits: list[dict[str, Any]] = []
    for doc, meta, dist in zip(
        results["documents"][0],
        results["metadatas"][0],
        results["distances"][0],
    ):
        hits.append({
            "text": doc,
            "chapter_id": meta.get("chapter_id", ""),
            "section_id": meta.get("section_id", ""),
            "chunk_index": meta.get("chunk_index", 0),
            "distance": dist,
        })

    return hits


# ── Kontextus összeállítása ──────────────────────────────────────────────
def build_context(hits: list[dict[str, Any]]) -> str:
    """
    A visszakapott chunk-okból összeállítja a kontextus szöveget,
    metaadat-hivatkozásokkal.
    """
    context_parts: list[str] = []
    for i, hit in enumerate(hits, start=1):
        source = hit["section_id"] if hit["section_id"] else hit["chapter_id"]
        context_parts.append(
            f"--- Forrás #{i}: {source} (fejezet: {hit['chapter_id']}) ---\n"
            f"{hit['text'].strip()}\n"
        )
    return "\n".join(context_parts)


# ── LLM generálás ───────────────────────────────────────────────────────
def generate_answer(query: str, context: str, model: str = LLM_MODEL) -> tuple[str, dict]:
    """
    Az Ollama LLM-mel generál választ a kontextus alapján.

    Returns:
        (answer, metrics) – a generált válasz szövege és az Ollama metrikái
        (eval_count, eval_duration stb.).
    """
    ensure_ollama(model=model)

    user_message = (
        f"Kontextus:\n{context}\n\n"
        f"Kérdés: {query}"
    )

    response = ollama.chat(
        model=model,
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user_message},
        ],
    )

    # Az Ollama válasza tartalmazza az eval_count és eval_duration adatokat
    metrics = {
        "eval_count": response.get("eval_count", 0),
        "eval_duration": response.get("eval_duration", 0),  # nanoszekundumban
        "prompt_eval_count": response.get("prompt_eval_count", 0),
        "total_duration": response.get("total_duration", 0),
    }

    return clean_contradictory_fallback(response["message"]["content"]), metrics


# ── Források formázása ──────────────────────────────────────────────────
def format_sources(hits: list[dict[str, Any]]) -> str:
    """Formázza a felhasznált forrásokat olvasható formában."""
    lines: list[str] = ["Felhasznált források:"]
    for i, hit in enumerate(hits, start=1):
        source = hit["section_id"] if hit["section_id"] else hit["chapter_id"]
        lines.append(f"  {i}. {source}  (cosine távolság: {hit['distance']:.4f})")
    return "\n".join(lines)


# ── Teljes RAG pipeline egyetlen kérdésre ────────────────────────────────
def ask(
    collection: chromadb.Collection,
    query: str,
    top_k: int = TOP_K,
    model: str = LLM_MODEL,
    verbose: bool = True,
) -> tuple[str, list[dict[str, Any]]]:
    """
    Teljes RAG pipeline: retrieval → kontextus → LLM generálás.

    Args:
        collection: A ChromaDB kollekció objektum.
        query: A felhasználói kérdés.
        top_k: Hány chunk-ot keresünk.
        model: Az Ollama modell neve.
        verbose: Ha True, kiírja a folyamat lépéseit és az eredményt.

    Returns:
        (answer, hits) – a generált válasz és a felhasznált chunk-ok.
    """
    if verbose:
        print(f"Keresés és válasz generálás...\n")

    start_time = time.time()
    hits = retrieve(collection, query, top_k=top_k)
    context = build_context(hits)
    answer, metrics = generate_answer(query, context, model=model)
    elapsed = time.time() - start_time

    if verbose:
        print("-" * 60)
        print(f"Válasz:\n\n{answer}")
        print("-" * 60)
        print(format_sources(hits))
        print(f"\nVálaszidő: {elapsed:.1f} mp")
        
        # Token/sec számítás
        if metrics["eval_count"] > 0 and metrics["eval_duration"] > 0:
            # eval_duration nanoszekundumban van, szekondra konvertálva
            eval_time_sec = metrics["eval_duration"] / 1_000_000_000
            tok_per_sec = metrics["eval_count"] / eval_time_sec
            print(f"Token sebesség (decode): {tok_per_sec:.2f} tok/sec")
            print(f"   (Generált tokenik: {metrics['eval_count']}, idő: {eval_time_sec:.2f} mp)")
        
        if metrics["prompt_eval_count"] > 0 and metrics["total_duration"] > 0:
            # total_duration szintén nanoszekundumban
            total_time_sec = metrics["total_duration"] / 1_000_000_000
            print(f"   Prompt feldolgozás: {metrics['prompt_eval_count']} token, teljes idő: {total_time_sec:.2f} mp\n")
        else:
            print()

    return answer, hits


# ── Interaktív terminál mód ──────────────────────────────────────────────
def interactive_loop(collection: chromadb.Collection) -> None:
    """Interaktív kérdés-válasz ciklus a terminálban."""
    print("\n" + "=" * 60)
    print("  Interaktív mód – BME TVSZ kérdezz-felelek")
    print("  Kilépés: 'exit', 'quit' vagy 'q'")
    print("=" * 60 + "\n")

    while True:
        try:
            query = input("Kérdés: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\n\nKilépés.")
            break

        if not query:
            continue
        if query.lower() in ("exit", "quit", "q"):
            print("Kilépés. Viszlát!")
            break

        ask(collection, query, verbose=True)


# ── Belépési pont ────────────────────────────────────────────────────────
def main() -> None:
    """Fő belépési pont: inicializálás, majd interaktív ciklus."""
    force = "--rebuild" in sys.argv
    collection = init_vectorstore(force_rebuild=force)
    interactive_loop(collection)


if __name__ == "__main__":
    main()
