"""
input_handler.py — PDF/TXT → clean spoken text

Pipeline:
  1. Extract text + tables from PDF (pdfplumber, column-aware)
  2. Remove page headers / footers / page numbers
  3. Remove footnotes
  4. Repair hyphenated line-breaks
  5. Convert tables → prose  (via Ollama or rule-based fallback)
  6. Handle figure captions
  7. Skip references section
  8. Replace URLs
  9. Convert formulas → spoken form
 10. Language detection
"""

import os
import re
from typing import Optional

# ── Optional imports ──────────────────────────────────────────────────────────
try:
    import pdfplumber
    _HAS_PDFPLUMBER = True
except ImportError:
    _HAS_PDFPLUMBER = False

try:
    from langdetect import detect as _langdetect
    _HAS_LANGDETECT = True
except ImportError:
    _HAS_LANGDETECT = False


# ══════════════════════════════════════════════════════════════════════════════
# 1. PDF EXTRACTION  (column-aware)
# ══════════════════════════════════════════════════════════════════════════════

def _extract_columns(page) -> str:
    """
    Detect if a page has two columns and extract them in reading order.
    Falls back to full-page extraction if single-column.
    """
    width = page.width
    mid = width / 2

    left  = page.within_bbox((0,      0, mid,   page.height))
    right = page.within_bbox((mid,    0, width, page.height))

    left_text  = left.extract_text()  or ""
    right_text = right.extract_text() or ""

    # Heuristic: if both halves have substantial text → two columns
    if len(left_text.strip()) > 100 and len(right_text.strip()) > 100:
        return left_text + "\n" + right_text

    return page.extract_text() or ""


def _extract_pdf_raw(path: str) -> tuple:
    """
    Extract text from PDF, removing table cells from body text
    and collecting table data separately for prose conversion.
    Strategy: extract_text() per page, then remove table cell content word by word.
    """
    if not _HAS_PDFPLUMBER:
        raise ImportError("pdfplumber nicht installiert: pip install pdfplumber")

    full_text = ""
    tables = []

    with pdfplumber.open(path) as pdf:
        for page_num, page in enumerate(pdf.pages, start=1):
            page_tables = page.find_tables()

            # Collect table data
            table_bboxes = []
            for t in page_tables:
                data = t.extract()
                if data and len(data) >= 2:
                    tables.append({"page": page_num, "data": data})
                    table_bboxes.append(t.bbox)

            if table_bboxes:
                # Extract all words, filter out those inside table bounding boxes
                words_outside = []
                all_words = page.extract_words(keep_blank_chars=False)
                prev_bottom = -1

                for word in all_words:
                    wx0, wtop, wx1, wbot = word["x0"], word["top"], word["x1"], word["bottom"]
                    in_table = any(
                        (bx0 - 5) <= wx0 and wtop >= (by0 - 5) and wx1 <= (bx1 + 5) and wbot <= (by1 + 5)
                        for bx0, by0, bx1, by1 in table_bboxes
                    )
                    if not in_table:
                        if prev_bottom > 0 and wtop - prev_bottom > 12:
                            words_outside.append("\n")
                        words_outside.append(word["text"])
                        prev_bottom = wbot

                # Insert table placeholder where the first table was
                first_table_top = min(bb[1] for bb in table_bboxes)
                # Find split point: words before table vs after
                before, after = [], []
                all_non_table = [w for w in page.extract_words() if not any(
                    (bx0-5) <= w["x0"] and w["top"] >= (by0-5) and w["x1"] <= (bx1+5) and w["bottom"] <= (by1+5)
                    for bx0, by0, bx1, by1 in table_bboxes
                )]
                for w in all_non_table:
                    if w["top"] < first_table_top:
                        before.append(w["text"])
                    else:
                        after.append(w["text"])

                placeholders = " ".join(f"<<<TABLE_{len(tables)-len(page_tables)+i}>>>"
                                        for i in range(len(page_tables)))
                page_text = " ".join(before) + " " + placeholders + " " + " ".join(after)
            else:
                page_text = _extract_columns(page)

            full_text += page_text + "\n"

    return full_text, tables



# ══════════════════════════════════════════════════════════════════════════════
# 2. CLEAN: headers, footers, page numbers
# ══════════════════════════════════════════════════════════════════════════════

def _remove_page_artifacts(text: str) -> str:
    lines = text.split("\n")
    cleaned = []

    for line in lines:
        stripped = line.strip()

        # Lone page numbers:  "4"  "- 4 -"  "Page 4"  "4 / 12"
        if re.fullmatch(r"[-–]?\s*\d{1,4}\s*[-–]?", stripped):
            continue
        if re.fullmatch(r"[Pp]age\s+\d+(\s+of\s+\d+)?", stripped):
            continue
        if re.fullmatch(r"\d+\s*/\s*\d+", stripped):
            continue

        # Journal / conference headers (short lines with Vol / Proc / arXiv / DOI)
        if re.search(r"\b(Vol\.|Volume|Proceedings|arXiv|DOI|ISSN|ISBN)\b", stripped, re.I):
            if len(stripped) < 120:
                continue

        # Running headers: all-caps short line
        if stripped.isupper() and 3 < len(stripped) < 60:
            continue

        cleaned.append(line)

    return "\n".join(cleaned)


# ══════════════════════════════════════════════════════════════════════════════
# 3. CLEAN: footnotes
# ══════════════════════════════════════════════════════════════════════════════

def _remove_footnotes(text: str) -> str:
    """
    Remove inline footnote markers and footnote blocks.
    Patterns:
      - Superscript-style numbers after words: word¹  word[1]  word^1
      - Footnote lines starting with ¹ / [1] / * followed by short text
    """
    # Remove inline markers
    text = re.sub(r"(\w)\[\d{1,3}\]", r"\1", text)   # word[1]
    text = re.sub(r"(\w)\^[\d,]+",    r"\1", text)   # word^1
    text = re.sub(r"(\w)[¹²³⁴⁵⁶⁷⁸⁹⁰]+", r"\1", text)  # word¹²

    # Remove footnote blocks (lines starting with number/symbol + short text)
    lines = text.split("\n")
    cleaned = []
    in_footnote_block = False

    for line in lines:
        stripped = line.strip()

        # Detect start of footnote block
        if re.match(r"^(\d{1,3}[.)]\s|\*\s|†\s|‡\s|[¹²³⁴⁵⁶⁷⁸⁹])", stripped):
            in_footnote_block = True
            continue

        # End footnote block on empty line or new paragraph
        if in_footnote_block and (stripped == "" or len(stripped) > 200):
            in_footnote_block = False

        if not in_footnote_block:
            cleaned.append(line)

    return "\n".join(cleaned)


# ══════════════════════════════════════════════════════════════════════════════
# 4. CLEAN: hyphenated line-breaks
# ══════════════════════════════════════════════════════════════════════════════

def _repair_hyphens(text: str) -> str:
    """
    'transfor-\nmer'  →  'transformer'
    'self-\nattention' → 'self-attention'  (keep intentional hyphens)
    """
    # Soft hyphen at end of line followed by lowercase → merge
    text = re.sub(r"(\w)-\n([a-zäöü])", r"\1\2", text)
    # Hard hyphen where both parts are clearly one word
    text = re.sub(r"([a-zäöü]{3,})-\n([a-zäöü]{3,})", r"\1\2", text)
    return text


# ══════════════════════════════════════════════════════════════════════════════
# 5. TABLES → PROSE
# ══════════════════════════════════════════════════════════════════════════════

def _table_to_prose_llm(table_data: list[list]) -> Optional[str]:
    """Try Ollama (local LLM) to convert table to natural prose."""
    try:
        import requests
        # Format table as simple string for LLM
        rows = []
        for row in table_data:
            rows.append(" | ".join(str(c or "").strip() for c in row))
        table_str = "\n".join(rows)

        prompt = (
            "Convert the following data table into one or two natural spoken sentences. "
            "Write as if you are reading it aloud in a lecture. "
            "Do not use bullet points. Output only the spoken text, nothing else.\n\n"
            f"Table:\n{table_str}"
        )

        resp = requests.post(
            "http://localhost:11434/api/generate",
            json={"model": "llama3.2", "prompt": prompt, "stream": False},
            timeout=15,
        )
        if resp.status_code == 200:
            result = resp.json().get("response", "").strip()
            if result:
                return result
    except Exception:
        pass
    return None


def _table_to_prose_rules(table_data: list[list]) -> str:
    """
    Rule-based fallback: convert table to readable sentences.
    Header row + data rows → "The table shows X. Row 1: A is B, C is D."
    """
    if not table_data:
        return ""

    header = [str(c or "").strip() for c in table_data[0]]
    rows   = table_data[1:]

    # Filter empty headers
    header = [h for h in header if h]
    if not header:
        return ""

    sentences = [f"The following table lists {', '.join(header)}."]

    for row in rows:
        cells = [str(c or "").strip() for c in row]
        if not any(cells):
            continue
        # Pair header with cell value
        pairs = []
        for h, c in zip(header, cells):
            if c and c != "—" and c != "-":
                pairs.append(f"{h}: {c}")
        if pairs:
            sentences.append(". ".join(pairs) + ".")

    return " ".join(sentences)


def _resolve_tables(text: str, tables: list[dict]) -> str:
    """Replace TABLE placeholders with prose."""
    import re as _re
    for i, t in enumerate(tables):
        placeholder = f"<<<TABLE_{i}>>>"
        if placeholder not in text:
            continue
        prose = _table_to_prose_llm(t["data"])
        if not prose:
            prose = _table_to_prose_rules(t["data"])
        text = text.replace(placeholder, f" {prose} ")
    # Clean up any leftover unresolved placeholders
    text = _re.sub(r"<<<TABLE_\d+>>>", "", text)
    return text


# ══════════════════════════════════════════════════════════════════════════════
# 6. FIGURE CAPTIONS
# ══════════════════════════════════════════════════════════════════════════════

def _handle_figure_captions(text: str) -> str:
    """
    'Figure 3: Attention weights...'  →  'Figure three shows: Attention weights...'
    'Fig. 3.'  →  'Figure three.'
    """
    nums = {
        "1":"one","2":"two","3":"three","4":"four","5":"five",
        "6":"six","7":"seven","8":"eight","9":"nine","10":"ten",
    }

    def expand_fig(m):
        n = nums.get(m.group(1), m.group(1))
        rest = m.group(2).strip(" :.")
        return f"Figure {n} shows: {rest}"

    text = re.sub(
        r"(?i)\b(?:figure|fig\.?)\s+(\d{1,2})[:\.]?\s*(.{0,120})",
        expand_fig,
        text,
    )

    # Table captions
    def expand_tab(m):
        n = nums.get(m.group(1), m.group(1))
        rest = m.group(2).strip(" :.")
        return f"Table {n} shows: {rest}"

    text = re.sub(
        r"(?i)\bTable\s+(\d{1,2})[:\.]?\s*(.{0,120})",
        expand_tab,
        text,
    )

    return text


# ══════════════════════════════════════════════════════════════════════════════
# 7. REFERENCES SECTION — skip
# ══════════════════════════════════════════════════════════════════════════════

def _remove_references(text: str) -> str:
    """Cut everything from 'References' / 'Bibliography' heading to end."""
    pattern = r"\n\s*(?:References|Bibliography|Literatur(?:verzeichnis)?|Quellen)\s*\n"
    match = re.search(pattern, text, re.IGNORECASE)
    if match:
        text = text[:match.start()]
    return text


# ══════════════════════════════════════════════════════════════════════════════
# 8. URLs
# ══════════════════════════════════════════════════════════════════════════════

def _replace_urls(text: str, lang: str = "en") -> str:
    replacement = "the linked resource" if lang == "en" else "der verlinkte Inhalt"
    text = re.sub(r"https?://\S+", replacement, text)
    text = re.sub(r"www\.\S+",     replacement, text)
    return text


# ══════════════════════════════════════════════════════════════════════════════
# 9. FORMULAS → spoken form
# ══════════════════════════════════════════════════════════════════════════════

FORMULA_MAP = [
    # Greek letters
    (r"\balpha\b",   "alpha"),
    (r"\bbeta\b",    "beta"),
    (r"\bgamma\b",   "gamma"),
    (r"\bdelta\b",   "delta"),
    (r"\bsigma\b",   "sigma"),
    (r"\blambda\b",  "lambda"),
    (r"\bepsilon\b", "epsilon"),
    (r"\btheta\b",   "theta"),
    (r"\bmu\b",      "myu"),
    # Math ops
    (r"sqrt\(([^)]+)\)",        r"the square root of \1"),
    (r"(\w+)\^T\b",             r"\1 transpose"),
    (r"(\w+)\^(\d+)\b",         r"\1 to the power of \2"),
    (r"(\w+)_(\w+)\b",          r"\1 sub \2"),
    (r"\bO\(n\^2\)",            "O of n squared"),
    (r"\bO\(n\s*log\s*n\)",     "O of n log n"),
    (r"\bO\(n\)",               "O of n"),
    (r"\bsoftmax\b",            "softmax"),
    (r"argmax",                 "arg max"),
    (r"\*\*",                   " times "),
    # Ranges / inequalities
    (r"(\d+)\s*<=\s*(\w+)\s*<=\s*(\d+)", r"\1 to \3"),
    # Common notation
    (r"\bd_k\b",                "d sub k"),
    (r"\bd_v\b",                "d sub v"),
    (r"\bQ\b",                  "Q"),
    (r"\bK\b",                  "K"),
    (r"\bV\b",                  "V"),
]

def _expand_formulas(text: str) -> str:
    for pattern, replacement in FORMULA_MAP:
        text = re.sub(pattern, replacement, text)

    # Remove leftover LaTeX-ish symbols
    text = re.sub(r"\\[a-zA-Z]+", "", text)   # \textbf etc.
    text = re.sub(r"[{}]",        "", text)   # braces
    text = re.sub(r"\$+",         "", text)   # dollar signs

    return text


# ══════════════════════════════════════════════════════════════════════════════
# 10. LANGUAGE DETECTION
# ══════════════════════════════════════════════════════════════════════════════

def _detect_language(text: str) -> str:
    if _HAS_LANGDETECT:
        try:
            return _langdetect(text[:2000])
        except Exception:
            pass
    return "en"


# ══════════════════════════════════════════════════════════════════════════════
# PUBLIC API
# ══════════════════════════════════════════════════════════════════════════════

def load_input(file_path: str) -> tuple[str, str]:
    """
    Load text from .txt or .pdf, apply full cleaning pipeline.

    Returns:
        (cleaned_text, language_code)
    """
    if not os.path.exists(file_path):
        raise FileNotFoundError(f"Datei nicht gefunden: {file_path}")

    ext = os.path.splitext(file_path)[1].lower()

    # ── Load raw text ─────────────────────────────────────────────────────────
    if ext == ".txt":
        with open(file_path, "r", encoding="utf-8") as f:
            text = f.read()
        tables = []

    elif ext == ".pdf":
        if not _HAS_PDFPLUMBER:
            raise ImportError("pip install pdfplumber")
        print("📄 Extrahiere PDF...")
        text, tables = _extract_pdf_raw(file_path)
        print(f"   → {len(tables)} Tabelle(n) gefunden")

    else:
        raise ValueError("Nur .txt und .pdf werden unterstützt.")

    # ── Detect language early (before heavy cleaning) ─────────────────────────
    lang = _detect_language(text)
    print(f"🌍 Erkannte Sprache: {lang}")

    # ── Cleaning pipeline ─────────────────────────────────────────────────────
    print("🧹 Bereinige Text...")

    text = _repair_hyphens(text)              # 1. Silbentrennung
    text = _remove_page_artifacts(text)       # 2. Seitenzahlen / Header
    text = _remove_footnotes(text)            # 3. Fußnoten
    text = _remove_references(text)           # 4. Literaturverzeichnis

    if ext == ".pdf":
        text = _resolve_tables(text, tables)  # 5. Tabellen → Prosa

    text = _handle_figure_captions(text)      # 6. Abbildungsbeschriftungen
    text = _replace_urls(text, lang)          # 7. URLs
    text = _expand_formulas(text)             # 8. Formeln

    # Final whitespace cleanup
    text = re.sub(r"\n{3,}", "\n\n", text)
    text = re.sub(r" {2,}", " ", text)
    text = text.strip()

    print(f"✅ Text bereit: {len(text)} Zeichen")
    return text, lang
