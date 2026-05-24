"""
BME TVSZ RAG adat-előkészítés Dockerhez és lokális futtatáshoz.

Csak akkor futtatja újra a PDF parse-olást, chunkolást vagy indexépítést,
ha a bemeneti fájl frissebb, mint a hozzá tartozó kimenet.
"""

import os
from pathlib import Path

from chunk_sections import OUTPUT_PATH as DEFAULT_CHUNKS_PATH
from chunk_sections import generate_chunks
from local_rag import CHROMA_DB_PATH, init_vectorstore
from run_parser import OUTPUT_PATH as DEFAULT_JSON_PATH
from run_parser import PDF_PATH as DEFAULT_PDF_PATH
from run_parser import run_parser


def _configured_path(env_name: str, default: Path | str) -> Path:
    return Path(os.environ.get(env_name, str(default)))


def _missing_or_older(target: Path, source: Path) -> bool:
    return not target.exists() or target.stat().st_mtime < source.stat().st_mtime


def main() -> None:
    pdf_path = _configured_path("TVSZ_PDF_PATH", DEFAULT_PDF_PATH)
    json_path = _configured_path("TVSZ_JSON_PATH", DEFAULT_JSON_PATH)
    chunks_path = _configured_path("TVSZ_CHUNKS_PATH", DEFAULT_CHUNKS_PATH)
    chroma_db_path = os.environ.get("CHROMA_DB_PATH", CHROMA_DB_PATH)

    if not pdf_path.exists():
        raise SystemExit(
            f"A TVSZ PDF nem található: {pdf_path}\n"
            "Add meg a TVSZ_PDF_PATH változóval, vagy tedd a fájlt a data/bme_tvsz.pdf útvonalra."
        )

    json_path.parent.mkdir(parents=True, exist_ok=True)
    chunks_path.parent.mkdir(parents=True, exist_ok=True)
    Path(chroma_db_path).mkdir(parents=True, exist_ok=True)

    if _missing_or_older(json_path, pdf_path):
        print(f"PDF parse újrafuttatása: {pdf_path} -> {json_path}")
        run_parser(pdf_path=pdf_path, output_path=json_path)
    else:
        print(f"PDF parse kihagyva, naprakész: {json_path}")

    if _missing_or_older(chunks_path, json_path):
        print(f"Chunkolás újrafuttatása: {json_path} -> {chunks_path}")
        generate_chunks(input_path=json_path, output_path=chunks_path)
    else:
        print(f"Chunkolás kihagyva, naprakész: {chunks_path}")

    init_vectorstore(
        chunks_path=str(chunks_path),
        chroma_db_path=str(chroma_db_path),
    )


if __name__ == "__main__":
    main()
