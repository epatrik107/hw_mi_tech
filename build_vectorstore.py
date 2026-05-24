"""
BME TVSZ – ChromaDB vektoradatbázis építése.

Beolvassa a data/bme_tvsz_chunks.json fájlt, és felépít belőle egy lokális
ChromaDB vektoradatbázist a data/chroma_db mappába.

Szükséges csomagok:
    pip install chromadb sentence-transformers
"""

import json
import os
import time
import warnings

# A nyilvánosan elérhető modelleknél szükségtelen az autentikáció –
# ezek az env var-ok és a warnings filter elnémítják a kapcsolódó figyelmeztetéseket.
os.environ.setdefault("HF_HUB_DISABLE_IMPLICIT_TOKEN", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
os.environ.setdefault("TRANSFORMERS_VERBOSITY", "error")
os.environ.setdefault("HF_HUB_VERBOSITY", "warning")
warnings.filterwarnings("ignore", message=".*unauthenticated.*", category=UserWarning)
warnings.filterwarnings("ignore", message=".*HF_TOKEN.*", category=UserWarning)

import chromadb
from chromadb.utils.embedding_functions import SentenceTransformerEmbeddingFunction

# ── Alapértelmezett beállítások ──────────────────────────────────────────
CHUNKS_PATH = os.environ.get("TVSZ_CHUNKS_PATH", os.path.join("data", "bme_tvsz_chunks.json"))
CHROMA_DB_PATH = os.environ.get("CHROMA_DB_PATH", os.path.join("data", "chroma_db"))
# Retrievalre hangolt multilingual embedding modell.
EMBEDDING_MODEL = os.environ.get("EMBEDDING_MODEL", "intfloat/multilingual-e5-base")
COLLECTION_NAME = os.environ.get("CHROMA_COLLECTION", "bme_tvsz")
BATCH_SIZE = int(os.environ.get("BATCH_SIZE", "100"))


# ── Fő függvény: vektoradatbázis felépítése ─────────────────────────────
def build_vectorstore(
    chunks_path=CHUNKS_PATH,
    chroma_db_path=CHROMA_DB_PATH,
    embedding_model=EMBEDDING_MODEL,
    collection_name=COLLECTION_NAME,
    batch_size=BATCH_SIZE,
):
    """
    Felépíti a ChromaDB vektoradatbázist a chunk-okból.

    Args:
        chunks_path: A bemeneti JSON fájl elérési útja.
        chroma_db_path: A ChromaDB adatbázis könyvtára.
        embedding_model: A sentence-transformers modell neve.
        collection_name: A Chroma kollekció neve.
        batch_size: Egy batch mérete (dokumentumok száma).

    Returns:
        collection: A létrehozott ChromaDB kollekció objektum.
    """
    print("=" * 60)
    print("BME TVSZ – ChromaDB vektoradatbázis építése")
    print("=" * 60)

    # ── 1. Chunks beolvasása ─────────────────────────────────────────
    print(f"\n[1/4] Chunks beolvasása: {chunks_path}")
    with open(chunks_path, "r", encoding="utf-8") as f:
        chunks = json.load(f)
    print(f"      Beolvasott chunk-ok száma: {len(chunks)}")

    # ── 2. Embedding modell betöltése ────────────────────────────────
    print(f"\n[2/4] Embedding modell betöltése: {embedding_model}")
    embedding_fn = SentenceTransformerEmbeddingFunction(
        model_name=embedding_model,
    )
    print("      Modell sikeresen betöltve.")

    # ── 3. ChromaDB inicializálása ───────────────────────────────────
    print(f"\n[3/4] ChromaDB inicializálása: {chroma_db_path}")
    client = chromadb.PersistentClient(path=chroma_db_path)

    # Korábbi kollekció törlése (ha létezik)
    try:
        client.delete_collection(name=collection_name)
        print(f"      Korábbi '{collection_name}' kollekció törölve.")
    except Exception:
        pass

    collection = client.get_or_create_collection(
        name=collection_name,
        embedding_function=embedding_fn,
        metadata={
            "hnsw:space": "cosine",
            "embedding_model": embedding_model,
        },
    )
    print(f"      Kollekció létrehozva: '{collection_name}'")

    # ── Adatok előkészítése ──────────────────────────────────────────
    ids = []
    documents = []
    metadatas = []

    for i, chunk in enumerate(chunks):
        chunk_id = (
            f"chunk_{i:04d}_"
            f"{chunk.get('section_id', 'unknown').replace(' ', '_').replace('.', '').replace('/', '-')}"
        )
        ids.append(chunk_id)
        documents.append(chunk["text"])
        metadatas.append({
            "chapter_id": chunk.get("chapter_id", ""),
            "section_id": chunk.get("section_id", ""),
            "chunk_index": chunk.get("chunk_index", 0),
        })

    # ── Batch-elt írás az adatbázisba ────────────────────────────────
    total = len(ids)
    num_batches = (total + batch_size - 1) // batch_size
    print(f"      Dokumentumok betöltése {num_batches} batch-ben ({batch_size}-as méretű)...")

    start_time = time.time()
    for batch_idx in range(num_batches):
        start = batch_idx * batch_size
        end = min(start + batch_size, total)

        collection.add(
            ids=ids[start:end],
            documents=documents[start:end],
            metadatas=metadatas[start:end],
        )
        print(f"      Batch {batch_idx + 1}/{num_batches} kész  ({end}/{total} dokumentum)")

    elapsed = time.time() - start_time
    print(f"      Összes dokumentum betöltve {elapsed:.1f} másodperc alatt.")

    return collection


# ── Sanity check: teszt keresés ──────────────────────────────────────────
def sanity_check(collection, query="Hány kredit szükséges az abszolutóriumhoz?", n_results=3):
    """
    Egyszerű teszt keresés a vektoradatbázisban.

    Args:
        collection: A ChromaDB kollekció objektum.
        query: A teszt kérdés szövege.
        n_results: Hány találatot kérünk.
    """
    print("\n[4/4] Sanity check – teszt keresés")
    print("-" * 60)
    print(f"  Kérdés: \"{query}\"\n")

    results = collection.query(
        query_texts=[query],
        n_results=n_results,
        include=["metadatas", "distances"],
    )

    print(f"  Top {n_results} találat:")
    print(f"  {'Rank':<6} {'section_id':<20} {'chapter_id':<25} {'distance (cosine)'}")
    print(f"  {'-'*6} {'-'*20} {'-'*25} {'-'*18}")

    for rank, (meta, dist) in enumerate(
        zip(results["metadatas"][0], results["distances"][0]), start=1
    ):
        print(
            f"  {rank:<6} {meta['section_id']:<20} {meta['chapter_id']:<25} {dist:.6f}"
        )

    print(f"\n{'=' * 60}")
    print("Kész! A vektoradatbázis sikeresen felépült.")
    print("=" * 60)

    return results


# ── Közvetlen futtatás ───────────────────────────────────────────────────
if __name__ == "__main__":
    coll = build_vectorstore()
    sanity_check(coll)
