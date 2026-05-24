"""
BME TVSZ – PDF parser.

Beolvassa a data/bme_tvsz.pdf fájlt, strukturált JSON-t készít belőle,
és elmenti data/bme_tvsz.json-be.

Szükséges csomagok:
    pip install PyMuPDF
"""

import fitz
import re
import json
import os
from pathlib import Path

PDF_PATH = Path(os.environ.get("TVSZ_PDF_PATH", "data/bme_tvsz.pdf"))
OUTPUT_PATH = Path(os.environ.get("TVSZ_JSON_PATH", "data/bme_tvsz.json"))

RE_CHAPTER = re.compile(r"^([IVXLC]+)\.\s*\d*\s*FEJEZET\s*$")
RE_SECTION = re.compile(r"^(\d+(/[A-Z])?\.\s*\u00a7)")
RE_PARAGRAPH = re.compile(r"^\((\d+)\)")
RE_POINT = re.compile(r"^([a-z])\)")
RE_SUBPOINT = re.compile(r"^([a-z]{2})\)")
RE_SENTENCE_END = re.compile(r"[.!?;:…]\s*$")


def extract_text_from_pdf(pdf_path=PDF_PATH):
    """PDF-ből nyers szöveget olvas ki BBox-szűréssel.

    A lap felső és alsó sávját levágjuk (12-12%), így a fejléc/lábléc
    és oldalszámok nem kerülnek a nyers szövegbe.
    """
    raw_pages: list[str] = []
    with fitz.open(str(pdf_path)) as doc:
        for page in doc:
            page_rect = page.rect
            top_cut = page_rect.height * 0.12
            bottom_limit = page_rect.height * 0.88
            clip = fitz.Rect(0, top_cut, page_rect.width, bottom_limit)
            raw_pages.append(page.get_text("text", clip=clip))
    return "".join(raw_pages)


def fix_line_wraps(text: str) -> str:
    """Bekezdésen belüli sortörések összefűzése szóközzel.

    Ha egy sor nem mondatvégi írásjellel vagy kettősponttal végződik,
    akkor a következő nem-üres sort szóközzel hozzácsatoljuk.
    """
    lines = text.split("\n")
    result_lines: list[str] = []
    buf = ""

    for i, raw_line in enumerate(lines):
        stripped = raw_line.rstrip()

        if not stripped:
            if buf:
                result_lines.append(buf)
                buf = ""
            result_lines.append(raw_line)
            continue

        next_non_empty = lines[i + 1].strip() if i + 1 < len(lines) else ""

        if not buf:
            buf = stripped
        else:
            buf += stripped

        if not next_non_empty:
            result_lines.append(buf)
            buf = ""
        elif buf.endswith("-") and next_non_empty and next_non_empty[0].islower():
            # Elválasztott szó: a kötőjel törlődik, a következő sor közvetlenül folytatja.
            buf = buf[:-1]
        elif RE_SENTENCE_END.search(buf):
            result_lines.append(buf)
            buf = ""
        else:
            buf += " "

    if buf:
        result_lines.append(buf)

    return "\n".join(result_lines)


def split_preamble_body(lines):
    """Szétválasztja a preambulumot és a törzset az első FEJEZET alapján."""
    first_chapter_idx = None
    for i, line in enumerate(lines):
        s = line.strip()
        if RE_CHAPTER.match(s):
            first_chapter_idx = i
            break

    if first_chapter_idx is None:
        raise ValueError("Nem található FEJEZET a szövegben!")

    print(f"Első fejezet kezdete: {first_chapter_idx}. sor")
    print(f"Tartalom: {lines[first_chapter_idx].strip()!r}")

    preamble_lines = lines[:first_chapter_idx]
    body_lines = lines[first_chapter_idx:]
    return preamble_lines, body_lines


def parse_tvsz(body_lines):
    """A TVSZ törzsét strukturált fejezet/szekció/bekezdés/pont hierarchiába rendezi."""
    result = []
    current_chapter = None
    current_section = None
    current_paragraph = None
    current_point = None
    current_subpoint = None

    def flush_implicit_paragraph():
        nonlocal current_section, current_paragraph, current_point, current_subpoint
        if current_section is not None and len(current_section["paragraphs"]) == 0:
            if current_section.get("_pending_text", "").strip():
                implicit_p = {
                    "id": "(1)",
                    "text": current_section.pop("_pending_text", ""),
                    "points": []
                }
                current_section["paragraphs"].append(implicit_p)
            else:
                current_section.pop("_pending_text", None)

    def get_deepest_text_target():
        if current_subpoint is not None:
            return current_subpoint
        if current_point is not None:
            return current_point
        if current_paragraph is not None:
            return current_paragraph
        if current_section is not None:
            return None
        if current_chapter is not None:
            return current_chapter
        return None

    def append_text(target, line):
        if target is None:
            if current_section is not None:
                current_section["_pending_text"] = current_section.get("_pending_text", "") + line + "\n"
            elif current_chapter is not None:
                current_chapter["text"] = current_chapter.get("text", "") + line + "\n"
        else:
            target["text"] = target.get("text", "") + line + "\n"

    for line in body_lines:
        stripped = line.strip()

        m_chapter = RE_CHAPTER.match(stripped)
        if m_chapter:
            flush_implicit_paragraph()
            current_chapter = {
                "id": m_chapter.group(1) + ". FEJEZET",
                "text": line + "\n",
                "sections": []
            }
            result.append(current_chapter)
            current_section = None
            current_paragraph = None
            current_point = None
            current_subpoint = None
            continue

        m_section = RE_SECTION.match(stripped)
        if m_section and current_chapter is not None:
            flush_implicit_paragraph()
            current_section = {
                "id": m_section.group(1).strip(),
                "text": line + "\n",
                "paragraphs": [],
                "_pending_text": ""
            }
            current_chapter["sections"].append(current_section)
            current_paragraph = None
            current_point = None
            current_subpoint = None
            continue

        m_para = RE_PARAGRAPH.match(stripped)
        if m_para and current_section is not None:
            if len(current_section["paragraphs"]) == 0 and current_section.get("_pending_text", "").strip():
                current_section["text"] += current_section.pop("_pending_text", "")
            else:
                current_section.pop("_pending_text", None)
            current_paragraph = {
                "id": "(" + m_para.group(1) + ")",
                "text": line + "\n",
                "points": []
            }
            current_section["paragraphs"].append(current_paragraph)
            current_point = None
            current_subpoint = None
            continue

        m_subpoint = RE_SUBPOINT.match(stripped)
        if m_subpoint and current_point is not None:
            current_subpoint = {
                "id": m_subpoint.group(1) + ")",
                "text": line + "\n"
            }
            if "subpoints" not in current_point:
                current_point["subpoints"] = []
            current_point["subpoints"].append(current_subpoint)
            continue

        m_point = RE_POINT.match(stripped)
        if m_point and current_paragraph is not None:
            current_subpoint = None
            current_point = {
                "id": m_point.group(1) + ")",
                "text": line + "\n",
                "subpoints": []
            }
            current_paragraph["points"].append(current_point)
            continue

        target = get_deepest_text_target()
        append_text(target, line)

    flush_implicit_paragraph()

    for chapter in result:
        for section in chapter.get("sections", []):
            section.pop("_pending_text", None)

    return result


def run_parser(pdf_path=PDF_PATH, output_path=OUTPUT_PATH):
    """
    Teljes pipeline: PDF → parse → JSON mentés + statisztikák.

    Returns:
        dict: A parse-olt output (preamble + chapters).
    """
    # Szöveg kinyerése (BBox-szűrt, oldalszámok nélkül)
    raw_text = extract_text_from_pdf(pdf_path)
    lines = raw_text.split("\n")
    print(f"Teljes szöveg: {len(raw_text)} karakter, {len(lines)} sor")

    # Preambulum / törzs szétválasztás
    preamble_lines, body_lines = split_preamble_body(lines)

    # Parszolás
    parsed = parse_tvsz(body_lines)
    preamble_text = "\n".join(preamble_lines)

    # Sorkötések (line-wrap) javítása az összes text mezőben
    preamble_text = fix_line_wraps(preamble_text)
    for chapter in parsed:
        chapter["text"] = fix_line_wraps(chapter.get("text", ""))
        for section in chapter.get("sections", []):
            section["text"] = fix_line_wraps(section.get("text", ""))
            for para in section.get("paragraphs", []):
                para["text"] = fix_line_wraps(para.get("text", ""))
                for point in para.get("points", []):
                    point["text"] = fix_line_wraps(point.get("text", ""))
                    for subpoint in point.get("subpoints", []):
                        subpoint["text"] = fix_line_wraps(subpoint.get("text", ""))

    output = {
        "preamble": preamble_text,
        "chapters": parsed
    }

    # Statisztikák
    total_sections = sum(len(ch["sections"]) for ch in parsed)
    total_paragraphs = sum(
        len(sec["paragraphs"])
        for ch in parsed for sec in ch["sections"]
    )
    total_points = sum(
        len(p["points"])
        for ch in parsed for sec in ch["sections"] for p in sec["paragraphs"]
    )
    total_subpoints = sum(
        len(pt.get("subpoints", []))
        for ch in parsed for sec in ch["sections"]
        for p in sec["paragraphs"] for pt in p["points"]
    )

    print(f"Fejezetek: {len(parsed)}")
    print(f"Paragrafusok (§): {total_sections}")
    print(f"Bekezdések: {total_paragraphs}")
    print(f"Pontok: {total_points}")
    print(f"Alpontok: {total_subpoints}")

    for ch in parsed:
        print(f"  {ch['id']}: {len(ch['sections'])} section")

    # JSON mentés
    json_str = json.dumps(output, ensure_ascii=False, indent=2)
    output_path.write_text(json_str, encoding="utf-8")
    print(f"\nJSON kiírva: {output_path}")
    print(f"JSON méret: {len(json_str)} karakter")

    # Validáció
    with open(output_path, "r", encoding="utf-8") as f:
        reloaded = json.load(f)
    assert len(reloaded["chapters"]) == len(parsed)
    print("JSON validáció sikeres.")

    # Struktúra előnézet
    first_ch = reloaded["chapters"][0]
    print(f"\nElső fejezet: {first_ch['id']}")
    print(f"  Szekciók száma: {len(first_ch['sections'])}")
    for sec in first_ch["sections"][:3]:
        print(f"    {sec['id']}")
        for p in sec["paragraphs"][:2]:
            pts = len(p["points"])
            print(f"      {p['id']} ({pts} pont)")

    return output


# Közvetlen futtatás
if __name__ == "__main__":
    run_parser()
