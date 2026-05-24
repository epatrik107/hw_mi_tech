"""
BME TVSZ – Chunk-ok generálása a strukturált JSON-ból.

Beolvassa a data/bme_tvsz.json fájlt, és a kért stratégia szerint
feldarabolja a szöveget, majd data/bme_tvsz_chunks.json-be menti.

Chunkolási stratégiák (``strategy`` paraméter):
    "section"   – Eredeti viselkedés: egy teljes § = egy chunk.
                  Gyors, de a hosszú §-ok levágódnak az embedding modellnél.
    "paragraph" – Bekezdésenkénti chunkolás: minden (N) bekezdés = egy chunk.
                  Megőrzi a strukturális határokat, ajánlott alapértelmezett.
    "sliding"   – Token-alapú csúszóablakos chunkolás: fix méretű, átfedéses
                  ablakokkal darabolja a szöveget.  A legjobb lefedettség,
                  de elveszíti a strukturális kontextust.

Szükséges csomag (sliding módhoz):
    pip install tiktoken
"""

import json
import os
import re
from pathlib import Path

# Alapértelmezett útvonalak
INPUT_PATH = Path(os.environ.get("TVSZ_JSON_PATH", "data/bme_tvsz.json"))
OUTPUT_PATH = Path(os.environ.get("TVSZ_CHUNKS_PATH", "data/bme_tvsz_chunks.json"))

# ── Token limitek (embedding modellhez) ───────────────────────────────────
MAX_CHUNK_TOKENS: int = 512

# ── Sliding-window paraméterek ──────────────────────────────────────────
# A teljes chunk (header + body) nem lépheti túl a 512 tokent.
SLIDING_MAX_TOKENS: int = MAX_CHUNK_TOKENS
SLIDING_OVERLAP_TOKENS: int = 80

# ── Paragraph-alapú chunkolás ───────────────────────────────────────────
PARAGRAPHS_PER_CHUNK: int = 3
PARAGRAPH_OVERLAP_TOKENS: int = 80


# ── Tokenizáló (tiktoken cl100k_base ≈ jó közelítés többnyelvű szöveghez) ──
def _get_tokenizer():
    """Lazán inicializált tiktoken tokenizáló."""
    try:
        import tiktoken
        return tiktoken.get_encoding("cl100k_base")
    except ImportError as exc:
        raise ImportError(
            "A 'tiktoken' csomag szükséges a token-limitált chunkoláshoz.\n"
            "Telepítés: pip install tiktoken"
        ) from exc


def _token_count(text: str, enc) -> int:
    return len(enc.encode(text))


def _split_header_body(text: str) -> tuple[str, str]:
    """Szétválasztja a chunk szövegét header és body részre."""
    if "\n\n" in text:
        header, body = text.split("\n\n", 1)
        return header + "\n\n", body
    return "", text


def _split_long_body_with_overlap(
    header: str,
    body: str,
    enc,
    max_total_tokens: int,
    overlap_tokens: int,
) -> list[str]:
    """A body szöveget tokenablakokra bontja úgy, hogy header+body <= limit maradjon."""
    header_tokens = _token_count(header, enc)
    body_budget = max_total_tokens - header_tokens
    if body_budget <= 0:
        raise ValueError(
            f"A header önmagában túl hosszú ({header_tokens} token), limit: {max_total_tokens}."
        )

    body_tokens = enc.encode(body)
    if len(body_tokens) <= body_budget:
        return [body]

    safe_overlap = max(0, min(overlap_tokens, body_budget - 1))
    step = max(1, body_budget - safe_overlap)

    parts: list[str] = []
    start = 0
    while start < len(body_tokens):
        end = min(start + body_budget, len(body_tokens))
        parts.append(enc.decode(body_tokens[start:end]))
        if end == len(body_tokens):
            break
        start += step
    return parts


def _fit_header_to_budget(
    header: str,
    enc,
    max_total_tokens: int,
    min_body_tokens: int = 32,
) -> str:
    """A headert szükség esetén rövidíti, hogy maradjon hely a body-nak is."""
    header_tokens = enc.encode(header)
    header_budget = max(1, max_total_tokens - min_body_tokens)
    if len(header_tokens) <= header_budget:
        return header

    trimmed = enc.decode(header_tokens[:header_budget]).rstrip()
    if not trimmed.endswith("\n\n"):
        trimmed += "\n\n"
    return trimmed


# ── Segédfüggvények ─────────────────────────────────────────────────────

def build_paragraph_text(paragraph: dict) -> str:
    """Egy bekezdés teljes szövegét állítja össze (pontokkal, alpontokkal)."""
    parts = [paragraph["text"]]
    for point in paragraph.get("points", []):
        parts.append(point["text"])
        for subpoint in point.get("subpoints", []):
            parts.append(subpoint["text"])
    return "".join(parts)


def extract_chapter_title(chapter_text: str) -> str:
    """Kivonja a fejezet címét a fejezet szövegéből."""
    lines = [l.strip() for l in chapter_text.strip().split("\n") if l.strip()]
    title_parts = []
    for line in lines:
        title_parts.append(line)
        if "FEJEZET" not in line:
            break
    return " ".join(title_parts)


def _make_header(chapter: dict, section: dict) -> str:
    """Fejléc szöveg: fejezet cím + § sor – minden chunk elején szerepel."""
    chapter_title = extract_chapter_title(chapter["text"])
    return (
        chapter["id"] + " – " + chapter_title + "\n"
        + section["text"].strip() + "\n\n"
    )


def _is_continuation_section(section: dict) -> bool:
    """
    Eldönti, hogy egy § valójában az előző § folytatása-e (PDF tördelési hiba).
    Önálló § szövege pl.: '147. §  [A végbizonyítvány]'
    Folytatás pl.: '146/E. § (1) bekezdés szerinti...' (nincs szögletes zárójel a cím helyén)
    """
    text = section.get("text", "")
    return not bool(re.search(r'§\s+\[', text))


# ── Stratégia 1: section (eredeti) ─────────────────────────────────────

def _chunks_section(chapter: dict, section: dict) -> list[dict]:
    """Egy teljes §-ból egyetlen chunk-ot készít (eredeti viselkedés)."""
    header = _make_header(chapter, section)
    body_parts = [
        build_paragraph_text(p) for p in section.get("paragraphs", [])
    ]
    return [{
        "chapter_id": chapter["id"],
        "section_id": section["id"],
        "chunk_index": 0,
        "text": header + "".join(body_parts),
    }]


# ── Stratégia 2: paragraph (bekezdésenkénti, ajánlott) ─────────────────

def _chunks_paragraph(
    chapter: dict,
    section: dict,
    paragraphs_per_chunk: int = PARAGRAPHS_PER_CHUNK,
    max_total_tokens: int = MAX_CHUNK_TOKENS,
    overlap_tokens: int = PARAGRAPH_OVERLAP_TOKENS,
    enc=None,
) -> list[dict]:
    """Bekezdésenkénti chunkolás tokenlimittel és hosszú bekezdés átfedéses vágásával."""
    if enc is None:
        enc = _get_tokenizer()

    paragraphs = section.get("paragraphs", [])
    header = _fit_header_to_budget(
        _make_header(chapter, section),
        enc=enc,
        max_total_tokens=max_total_tokens,
    )

    chunks: list[dict] = []

    def append_chunk(body_text: str) -> None:
        chunks.append({
            "chapter_id": chapter["id"],
            "section_id": section["id"],
            "chunk_index": len(chunks),
            "text": header + body_text,
        })

    if not paragraphs:
        for part in _split_long_body_with_overlap(
            header=header,
            body="",
            enc=enc,
            max_total_tokens=max_total_tokens,
            overlap_tokens=overlap_tokens,
        ):
            append_chunk(part)
        return chunks

    current_parts: list[str] = []
    current_token_count = 0
    current_para_count = 0

    header_tokens = _token_count(header, enc)
    body_budget = max_total_tokens - header_tokens
    if body_budget <= 0:
        body_budget = 1

    for paragraph in paragraphs:
        para_text = build_paragraph_text(paragraph)
        para_tokens = _token_count(para_text, enc)

        if para_tokens > body_budget:
            if current_parts:
                append_chunk("".join(current_parts))
                current_parts = []
                current_token_count = 0
                current_para_count = 0

            for part in _split_long_body_with_overlap(
                header=header,
                body=para_text,
                enc=enc,
                max_total_tokens=max_total_tokens,
                overlap_tokens=overlap_tokens,
            ):
                append_chunk(part)
            continue

        would_exceed_tokens = (current_token_count + para_tokens) > body_budget
        reached_para_target = current_para_count >= paragraphs_per_chunk
        if current_parts and (would_exceed_tokens or reached_para_target):
            append_chunk("".join(current_parts))
            current_parts = []
            current_token_count = 0
            current_para_count = 0

        current_parts.append(para_text)
        current_token_count += para_tokens
        current_para_count += 1

    if current_parts:
        append_chunk("".join(current_parts))

    return chunks


# ── Stratégia 3: sliding window (token-alapú, átfedéses) ───────────────

def _chunks_sliding(
    chapter: dict,
    section: dict,
    max_tokens: int = SLIDING_MAX_TOKENS,
    overlap_tokens: int = SLIDING_OVERLAP_TOKENS,
    enc=None,
) -> list[dict]:
    """Token-alapú csúszóablakos chunkolás, teljes chunk tokenlimittel."""
    if enc is None:
        enc = _get_tokenizer()

    header = _fit_header_to_budget(
        _make_header(chapter, section),
        enc=enc,
        max_total_tokens=max_tokens,
    )
    full_body = "".join(
        build_paragraph_text(p) for p in section.get("paragraphs", [])
    )

    body_parts = _split_long_body_with_overlap(
        header=header,
        body=full_body,
        enc=enc,
        max_total_tokens=max_tokens,
        overlap_tokens=overlap_tokens,
    )

    return [{
        "chapter_id": chapter["id"],
        "section_id": section["id"],
        "chunk_index": idx,
        "text": header + body,
    } for idx, body in enumerate(body_parts)]


# ── Continuation merge (közös logika) ───────────────────────────────────

def _merge_continuations(
    raw_chunks: list[dict],
    enc=None,
    max_total_tokens: int = MAX_CHUNK_TOKENS,
) -> list[dict]:
    """Continuation merge, de a tokenlimitet nem lépi túl."""
    merged: list[dict] = []
    for chunk in raw_chunks:
        is_cont = chunk.pop("_is_continuation", False)
        if is_cont and merged and merged[-1]["chapter_id"] == chunk["chapter_id"]:
            cont_body = (
                chunk["text"].split("\n\n", 1)[-1]
                if "\n\n" in chunk["text"]
                else chunk["text"]
            )
            candidate_text = merged[-1]["text"].rstrip() + "\n" + cont_body.lstrip()
            if enc is not None and _token_count(candidate_text, enc) > max_total_tokens:
                merged.append(chunk)
            else:
                merged[-1]["text"] = candidate_text
        else:
            merged.append(chunk)
    return merged


def _enforce_max_chunk_tokens(
    chunks: list[dict],
    enc,
    max_total_tokens: int,
    overlap_tokens: int,
) -> list[dict]:
    """Biztonsági lépés: bármely túl hosszú chunkot újravág átfedéssel."""
    safe: list[dict] = []
    for chunk in chunks:
        token_len = _token_count(chunk["text"], enc)
        if token_len <= max_total_tokens:
            safe.append(chunk)
            continue

        header, body = _split_header_body(chunk["text"])
        header = _fit_header_to_budget(
            header,
            enc=enc,
            max_total_tokens=max_total_tokens,
        )
        parts = _split_long_body_with_overlap(
            header=header,
            body=body,
            enc=enc,
            max_total_tokens=max_total_tokens,
            overlap_tokens=overlap_tokens,
        )
        for part in parts:
            safe.append({
                "chapter_id": chunk.get("chapter_id", ""),
                "section_id": chunk.get("section_id", ""),
                "chunk_index": chunk.get("chunk_index", 0),
                "text": header + part,
            })
    return safe


def _renumber_chunk_indexes(chunks: list[dict]) -> None:
    """A chunk_index értékeket szekción belül újraszámozza 0..N-1-re."""
    counters: dict[tuple[str, str], int] = {}
    for chunk in chunks:
        key = (chunk.get("chapter_id", ""), chunk.get("section_id", ""))
        idx = counters.get(key, 0)
        chunk["chunk_index"] = idx
        counters[key] = idx + 1


# ── Fő belépési pont ────────────────────────────────────────────────────

def generate_chunks(
    input_path=INPUT_PATH,
    output_path=OUTPUT_PATH,
    strategy: str = "paragraph",
    paragraphs_per_chunk: int = PARAGRAPHS_PER_CHUNK,
    max_tokens: int = SLIDING_MAX_TOKENS,
    overlap_tokens: int = SLIDING_OVERLAP_TOKENS,
):
    """
    Beolvassa a strukturált JSON-t, chunk-okat generál, és elmenti.

    Args:
        input_path:          A bemeneti JSON fájl útvonala.
        output_path:         A kimeneti chunk JSON fájl útvonala.
        strategy:            Chunkolási stratégia:
                               "section"   – egy § = egy chunk (eredeti)
                               "paragraph" – bekezdésenkénti (ajánlott, alapértelmezett)
                               "sliding"   – token-alapú csúszóablak
        paragraphs_per_chunk: "paragraph" módban hány bekezdés kerül egy chunk-ba.
        max_tokens:           "sliding" módban az ablak mérete tokenekben.
        overlap_tokens:       "sliding" módban az átfedés mérete tokenekben.

    Returns:
        list[dict]: A generált chunk-ok listája.
    """
    print(f"Chunkolási stratégia: '{strategy}'")
    allowed_strategies = {"section", "paragraph", "sliding"}
    if strategy not in allowed_strategies:
        raise ValueError(
            f"Ismeretlen stratégia: '{strategy}'. "
            "Válassz: 'section', 'paragraph' vagy 'sliding'."
        )

    if strategy == "paragraph":
        print(f"  bekezdések / chunk: {paragraphs_per_chunk}")
        print(f"  max chunk token: {max_tokens}, átfedés: {overlap_tokens} token")
    elif strategy == "sliding":
        print(f"  max chunk token: {max_tokens}, átfedés: {overlap_tokens} token")

    with open(input_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    enc = _get_tokenizer()

    raw_chunks: list[dict] = []
    for chapter in data.get("chapters", []):
        for section in chapter.get("sections", []):
            is_cont = _is_continuation_section(section)

            if strategy == "section":
                new_chunks = _chunks_section(chapter, section)
            elif strategy == "paragraph":
                new_chunks = _chunks_paragraph(
                    chapter, section,
                    paragraphs_per_chunk=paragraphs_per_chunk,
                    max_total_tokens=max_tokens,
                    overlap_tokens=overlap_tokens,
                    enc=enc,
                )
            elif strategy == "sliding":
                new_chunks = _chunks_sliding(
                    chapter, section,
                    max_tokens=max_tokens,
                    overlap_tokens=overlap_tokens,
                    enc=enc,
                )
            else:
                raise ValueError(
                    f"Ismeretlen stratégia: '{strategy}'. "
                    "Válassz: 'section', 'paragraph' vagy 'sliding'."
                )

            # Az első chunk-ot jelöljük meg, ha continuation § (merge-hez)
            new_chunks[0]["_is_continuation"] = is_cont
            raw_chunks.extend(new_chunks)

    chunks = _merge_continuations(raw_chunks, enc=enc, max_total_tokens=max_tokens)
    chunks = _enforce_max_chunk_tokens(
        chunks,
        enc=enc,
        max_total_tokens=max_tokens,
        overlap_tokens=overlap_tokens,
    )
    _renumber_chunk_indexes(chunks)

    output_path = Path(output_path)
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(chunks, f, ensure_ascii=False, indent=2)

    print(f"Chunks száma: {len(chunks)}")
    print(f"Kimenet: {output_path}")
    print(f"Méret: {output_path.stat().st_size:,} byte")

    # Validáció
    with open(output_path, "r", encoding="utf-8") as f:
        reloaded = json.load(f)
    assert len(reloaded) == len(chunks), "Validációs hiba: eltérő chunk-szám!"
    print("JSON validáció sikeres.")

    # Statisztika: chunk hosszak tokenekben (ha tiktoken elérhető)
    _print_stats(chunks, enc=enc, max_tokens=max_tokens)

    if chunks:
        print(f"\n--- Első chunk (első 500 karakter) ---")
        print(chunks[0]["text"][:500])

    return chunks


def _print_stats(chunks: list[dict], enc, max_tokens: int) -> None:
    """Token- és karakter-statisztika a chunk-okról."""
    lengths = [len(c["text"]) for c in chunks]
    token_lengths = [_token_count(c["text"], enc) for c in chunks]
    if not lengths:
        return

    print(f"\n--- Chunk-hossz statisztika (karakterek) ---")
    print(f"  Összesen:   {len(lengths)} chunk")
    print(f"  Min:        {min(lengths):,} kar")
    print(f"  Max:        {max(lengths):,} kar")
    print(f"  Átlag:      {sum(lengths)//len(lengths):,} kar")

    print(f"\n--- Chunk-hossz statisztika (tokenek) ---")
    print(f"  Min:        {min(token_lengths)} token")
    print(f"  Max:        {max(token_lengths)} token")
    print(f"  Átlag:      {sum(token_lengths)//len(token_lengths)} token")
    over_limit = sum(1 for t in token_lengths if t > max_tokens)
    print(f"  >{max_tokens} token: {over_limit} db")


# Ha közvetlenül futtatjuk a szkriptet
if __name__ == "__main__":
    import sys
    strat = sys.argv[1] if len(sys.argv) > 1 else "paragraph"
    generate_chunks(strategy=strat)
