"""
text_adapter.py — Written text → natural spoken English

The core insight: written and spoken language differ structurally.
This module transforms academic/technical written text into text
that sounds natural when read aloud by a TTS model.

Pipeline order matters — each step assumes previous steps are done:
  1.  Paragraph breaks → sentence pauses
  2.  Basic symbol cleanup
  3.  Gedankenstrich einschübe (parenthetical dashes) → spoken pauses
  4.  Numbered headings → "Section one. Title."
  5.  Citations & footnotes → removed
  6.  Table rows → spoken sentences
  7.  Mathematical formulas → spoken form
  8.  Ranges (10-100, 10–100) → "ten to one hundred"
  9.  Slashes → "or"
 10.  Acronyms → automatic pronounce-or-spell-out
 11.  Abbreviations → expanded
 12.  Bullets & lists → prose sentences
 13.  Units (32ms, 4GB) → spoken
 14.  Model names (GPT-4) → spoken
 15.  Numbers → words
 16.  Structural pauses (: ;) → punctuation
 17.  Long sentence splitting → shorter spoken units
 18.  Prosody injection per style
 19.  Style template (intro/outro)
"""

import re


# ══════════════════════════════════════════════════════════════════════════════
# 0. NUMBER HELPERS
# ══════════════════════════════════════════════════════════════════════════════

def _n2w(num_str):
    """Convert integer string to English words."""
    try:
        num = int(str(num_str).split(".")[0].replace(",", ""))
    except (ValueError, TypeError):
        return str(num_str)
    ones  = ["", "one", "two", "three", "four", "five", "six", "seven",
             "eight", "nine", "ten", "eleven", "twelve", "thirteen",
             "fourteen", "fifteen", "sixteen", "seventeen", "eighteen", "nineteen"]
    tens_ = ["", "", "twenty", "thirty", "forty", "fifty",
             "sixty", "seventy", "eighty", "ninety"]
    if num == 0:   return "zero"
    if num < 0:    return "minus " + _n2w(-num)
    if num < 20:   return ones[num]
    if num < 100:
        t, o = divmod(num, 10)
        return tens_[t] + ("-" + ones[o] if o else "")
    if num < 1000:
        h, r = divmod(num, 100)
        return ones[h] + " hundred" + (" " + _n2w(r) if r else "")
    if num < 1_000_000:
        th, r = divmod(num, 1000)
        return _n2w(th) + " thousand" + (" " + _n2w(r) if r else "")
    if num < 1_000_000_000:
        m, r = divmod(num, 1_000_000)
        return _n2w(m) + " million" + (" " + _n2w(r) if r else "")
    b, r = divmod(num, 1_000_000_000)
    return _n2w(b) + " billion" + (" " + _n2w(r) if r else "")


def _n2w_decimal(num_str: str) -> str:
    """Convert decimal string like '4.7' to 'four point seven'."""
    if "." in num_str:
        whole, dec = num_str.split(".", 1)
        return _n2w(whole) + " point " + " ".join(_n2w(d) for d in dec)
    return _n2w(num_str)


def _ordinal(num):
    special = {1:"first",2:"second",3:"third",4:"fourth",5:"fifth",
               6:"sixth",7:"seventh",8:"eighth",9:"ninth",10:"tenth",
               11:"eleventh",12:"twelfth",13:"thirteenth",20:"twentieth",
               30:"thirtieth",40:"fortieth"}
    if num in special: return special[num]
    w = _n2w(num)
    return (w[:-1] + "ieth") if w.endswith("y") else w + "th"


# ══════════════════════════════════════════════════════════════════════════════
# 1. PARAGRAPH BREAKS
# Double newline = new paragraph = natural pause in speech
# ══════════════════════════════════════════════════════════════════════════════

def _handle_paragraphs(text: str) -> str:
    """Convert paragraph breaks to sentence-ending periods for TTS pause."""
    text = re.sub(r"\n\s*\n", ". ", text)   # double newline → period
    text = text.replace("\n", " ")           # single newline → space
    return text


# ══════════════════════════════════════════════════════════════════════════════
# 2. BASIC SYMBOL CLEANUP
# ══════════════════════════════════════════════════════════════════════════════

def _clean_symbols(text: str) -> str:
    """Replace/remove symbols that TTS cannot handle."""
    # Typographic quotes → remove (TTS doesn't need them)
    text = re.sub(r'["\u201c\u201d\u00ab\u00bb]', '', text)
    text = re.sub(r"[\u2018\u2019]", "'", text)

    # Math symbols → spoken
    text = text.replace("±", " plus or minus ")
    text = text.replace("×", " times ")
    text = text.replace("÷", " divided by ")
    text = text.replace("≠", " is not equal to ")
    text = text.replace("≈", " approximately ")
    text = text.replace("∞", " infinity ")
    text = text.replace("∑", " sum of ")
    text = text.replace("∏", " product of ")
    text = text.replace("∫", " integral of ")
    text = text.replace("∂", " partial derivative of ")
    text = text.replace("∇", " gradient of ")
    text = text.replace("∈", " is in ")
    text = text.replace("∉", " is not in ")
    text = text.replace("⊆", " is a subset of ")
    text = text.replace("∪", " union ")
    text = text.replace("∩", " intersection ")
    text = text.replace("∀", " for all ")
    text = text.replace("∃", " there exists ")
    text = text.replace("→", ", which leads to ")
    text = text.replace("←", ", which comes from ")
    text = text.replace("↑", " increases ")
    text = text.replace("↓", " decreases ")
    text = text.replace("↔", " corresponds to ")
    text = text.replace("⟹", ", which implies ")
    text = text.replace("≡", " is equivalent to ")
    text = text.replace("∝", " is proportional to ")
    text = text.replace("©", "")
    text = text.replace("®", "")
    text = text.replace("™", "")

    # Ellipsis
    text = text.replace("…", ", ")

    # Multiple punctuation → single
    text = re.sub(r"([.!?]){2,}", r"\1", text)

    return text


# ══════════════════════════════════════════════════════════════════════════════
# 3. GEDANKENSTRICH EINSCHÜBE (PARENTHETICAL DASHES)
# "the model — which was trained on 500B tokens — achieves..."
#   → "the model, which was trained on five hundred billion tokens, achieves..."
# ══════════════════════════════════════════════════════════════════════════════

def _handle_parenthetical_dashes(text: str) -> str:
    """
    Em-dash parentheticals → commas (natural spoken pause).
    En-dash between words → comma.
    Only applies to word—word patterns, not number ranges.
    """
    # Em-dash between words (parenthetical): word — phrase — word
    text = re.sub(r"(\w)\s*—\s*(\w)", r"\1, \2", text)
    text = re.sub(r"(\w)\s*–\s*(\w)", r"\1, \2", text)
    return text


# ══════════════════════════════════════════════════════════════════════════════
# 4. NUMBERED HEADINGS
# "1. Background The transformer..." → "Section one. Background. The transformer..."
# Works on flat PDF text with no newlines.
# ══════════════════════════════════════════════════════════════════════════════

def _handle_headings(text: str) -> str:
    """
    Detect numbered section headings in flat text and add natural speech pauses.
    Pattern: digit + period + TitleCase word(s) + body text starting with capital.
    """
    def repl(m):
        num   = m.group(1)
        title = m.group(2).strip()
        rest  = m.group(3)
        if 1 <= len(title.split()) <= 6:
            # Period after number and after title = two distinct TTS pauses
            return f". Section {_n2w(num)}. {title}. {rest}"
        return m.group(0)

    text = re.sub(
        r"(\d{1,2})\. +([A-Z][A-Za-z&\-]{1,30}(?:\s+[A-Z&][A-Za-z&\-]{0,25}){0,5})\s+([A-Z][a-z])",
        repl, text
    )
    return text


# ══════════════════════════════════════════════════════════════════════════════
# 5. CITATIONS & FOOTNOTES
# ══════════════════════════════════════════════════════════════════════════════

def _remove_citations(text: str) -> str:
    """Remove inline citations and footnote markers — they don't add spoken value."""
    # (Author et al., 2022) style
    text = re.sub(r"\([A-Z][a-zA-Z]+(?:\s+et\s+al\.?)?,?\s*\d{4}\)", "", text)
    # [1], [1,2,3] style
    text = re.sub(r"\[\d+(?:,\s*\d+)*\]", "", text)
    # (see X), (cf. X) style
    text = re.sub(r"\((?:see|cf\.?|compare|refer to)[^)]{0,80}\)", "", text)
    # (p < 0.05) style stats
    text = re.sub(r"\(p\s*[<>≤≥]\s*[\d.]+\)", "", text)
    # Superscript footnote markers: word¹ word[3] word^2
    text = re.sub(r"(\w)[¹²³⁴⁵⁶⁷⁸⁹⁰]+", r"\1", text)
    text = re.sub(r"(\w)\[\d{1,3}\]", r"\1", text)
    text = re.sub(r"(\w)\^\d{1,2}\b", r"\1", text)
    return text


# ══════════════════════════════════════════════════════════════════════════════
# 6. TABLE ROWS
# ══════════════════════════════════════════════════════════════════════════════

def _speak_model_name(name: str) -> str:
    name = name.strip().rstrip("*")
    m = re.match(r"^([A-Za-z]+)-?(\d)$", name)
    if m: return " ".join(m.group(1).upper()) + " " + _n2w(m.group(2))
    m2 = re.match(r"^([A-Za-z]+)\s+(\d)$", name)
    if m2: return m2.group(1) + " " + _n2w(m2.group(2))
    return name


def _expand_scale(s: str) -> str:
    s = s.strip()
    prefix = ""
    if s.startswith("~"):  prefix = "approximately "; s = s[1:]
    if s.startswith(">"): prefix = "over "; s = s[1:]
    if s.startswith("<"): prefix = "under "; s = s[1:]
    scale_map = {"B":"billion","M":"million","K":"thousand","T":"trillion",
                 "b":"billion","m":"million","k":"thousand","t":"trillion"}
    m = re.match(r"(\d+(?:\.\d+)?)([BMKTbmkt])", s.rstrip("est.").rstrip("."))
    if m:
        return prefix + _n2w_decimal(m.group(1)) + " " + scale_map.get(m.group(2), m.group(2))
    return prefix + s


def _clean_table_rows(text: str) -> str:
    def rewrite_row(m):
        model  = m.group(1).strip().rstrip("*")
        year   = m.group(2)
        params = m.group(3)
        rest   = re.sub(r"[—\-]|est\.?|\*", "", (m.group(4) or "")).strip()
        y = int(year)
        h, r = y // 100, y % 100
        year_spoken = _n2w(h) + " " + ("oh " + _n2w(r) if r < 10 else _n2w(r))
        sentence = f"{_speak_model_name(model)}, released in {year_spoken}, has {_expand_scale(params)} parameters"
        heads = re.search(r"\d+", rest)
        if heads: sentence += f", with {_n2w(heads.group(0))} attention heads"
        return sentence + ". "
    text = re.sub(
        r"([A-Z][A-Za-z0-9-]*(?:\s\d)?)\*?\s+((?:19|20)\d{2})\s+([~>]?\d+(?:\.\d+)?[BMKTbmkt](?:est\.?)?)([^\n.!?A-Z]{0,25})?",
        rewrite_row, text
    )
    return text


# ══════════════════════════════════════════════════════════════════════════════
# 7. MATHEMATICAL FORMULAS
# ══════════════════════════════════════════════════════════════════════════════

def _expand_formulas(text: str) -> str:
    # Named functions — order matters, longest first
    text = re.sub(r"\bsoftmax\s*\(([^)]{1,60})\)", lambda m: f"softmax of {m.group(1)}", text, flags=re.I)
    text = re.sub(r"\bsigmoid\s*\(([^)]{1,60})\)", lambda m: f"sigmoid of {m.group(1)}", text, flags=re.I)
    text = re.sub(r"\btanh\s*\(([^)]{1,60})\)",    lambda m: f"tanh of {m.group(1)}", text, flags=re.I)
    text = re.sub(r"\bsqrt\s*\(([^)]{1,60})\)",    lambda m: f"the square root of {m.group(1)}", text, flags=re.I)
    text = re.sub(r"\bsqrt\b", "square root", text, flags=re.I)
    text = re.sub(r"\blog\s*\(([^)]{1,40})\)",     lambda m: f"log of {m.group(1)}", text, flags=re.I)
    text = re.sub(r"\bexp\s*\(([^)]{1,40})\)",     lambda m: f"e to the power of {m.group(1)}", text, flags=re.I)
    text = re.sub(r"\bargmax\b", "arg max", text, flags=re.I)
    text = re.sub(r"\bargmin\b", "arg min", text, flags=re.I)

    # Complexity notation
    text = re.sub(r"\bO\s*\(\s*n\s*\^\s*2\s*\)",      "O of n squared", text)
    text = re.sub(r"\bO\s*\(\s*n\s*\^\s*(\w+)\s*\)",  r"O of n to the power of \1", text)
    text = re.sub(r"\bO\s*\(\s*n\s*log\s*n\s*\)",     "O of n log n", text)
    text = re.sub(r"\bO\s*\(\s*n\s*\)",               "O of n", text)
    text = re.sub(r"\bO\s*\(\s*1\s*\)",               "O of one", text)

    # Subscripts and superscripts
    text = re.sub(r"\b([a-zA-Z])\s*_\s*([a-zA-Z0-9]+)\b", r"\1 sub \2", text)
    text = re.sub(r"(\w+)\s*\^\s*2\b",   r"\1 squared", text)
    text = re.sub(r"(\w+)\s*\^\s*T\b",   r"\1 transpose", text)
    text = re.sub(r"(\w+)\s*\^\s*(-?\w+)", r"\1 to the power of \2", text)

    # Scientific notation: 1e-5 → one times ten to the minus five
    text = re.sub(
        r"\b(\d+(?:\.\d+)?)e([+-]?\d+)\b",
        lambda m: _n2w_decimal(m.group(1)) + " times ten to the " +
                  ("minus " if m.group(2).startswith("-") else "power of ") +
                  _n2w(m.group(2).lstrip("+-")),
        text, flags=re.I
    )

    # Greek letters (common in ML/math)
    for sym, spoken in [
        ("alpha","alpha"), ("beta","beta"), ("gamma","gamma"), ("delta","delta"),
        ("epsilon","epsilon"), ("theta","theta"), ("lambda","lambda"),
        ("sigma","sigma"), ("mu","myu"), ("tau","tau"), ("phi","phi"),
        ("omega","omega"), ("eta","eta"), ("rho","rho"), ("kappa","kappa"),
    ]:
        text = re.sub(rf"\b{sym}\b", spoken, text, flags=re.I)

    # Comparison operators (before number expansion)
    text = re.sub(r"\s*≥\s*(\S)", r" at least \1", text)
    text = re.sub(r"\s*≤\s*(\S)", r" at most \1", text)
    text = re.sub(r"\s*>\s*(\d)", r" greater than \1", text)
    text = re.sub(r"\s*<\s*(\d)", r" less than \1", text)
    text = re.sub(r"~\s*(\d)",    r"approximately \1", text)

    # Operators
    text = re.sub(r"\s\*\s", " times ", text)
    text = re.sub(r"\s/\s",  " divided by ", text)

    # LaTeX residue
    text = re.sub(r"\\[a-zA-Z]+\{[^}]*\}", "", text)
    text = re.sub(r"\\[a-zA-Z]+", "", text)
    text = re.sub(r"[${}]", "", text)

    return text


# ══════════════════════════════════════════════════════════════════════════════
# 8. RANGES
# The key insight: a hyphen/dash between two numbers is ALWAYS a range.
# Between words it is ALWAYS a compound. This is unambiguous.
# 10-100    → "ten to one hundred"
# 10-100x   → "ten to one hundred times"
# 0.1-0.9   → "zero point one to zero point nine"
# state-of-the-art → unchanged (letters, not numbers)
# ══════════════════════════════════════════════════════════════════════════════

def _expand_ranges(text: str) -> str:
    """
    Convert numeric ranges to spoken form.
    Rule: if BOTH sides of - or – are numbers → it's a range.
    If either side is a word → it's a compound → leave alone.
    """
    def range_repl(m):
        left  = m.group(1)
        right = m.group(2)
        suffix = m.group(3) or ""
        spoken = _n2w_decimal(left) + " to " + _n2w_decimal(right)
        if suffix == "x":
            spoken += " times"
        return spoken

    # number - number (optionally followed by x for multiplier ranges)
    text = re.sub(
        r"\b(\d+(?:\.\d+)?)[\-\u2013\u2014](\d+(?:\.\d+)?)(x)?(?!\w)",
        range_repl, text
    )
    return text


# ══════════════════════════════════════════════════════════════════════════════
# 9. SLASHES
# train/test/validation → "train, test, or validation"
# precision/recall      → "precision or recall"
# ══════════════════════════════════════════════════════════════════════════════

def _resolve_slashes(text: str) -> str:
    def multi(m):
        parts = m.group(0).split("/")
        if len(parts) == 2: return parts[0] + " or " + parts[1]
        return ", ".join(parts[:-1]) + ", or " + parts[-1]
    return re.sub(r"\b\w+(?:/\w+)+\b", multi, text)


# ══════════════════════════════════════════════════════════════════════════════
# 10. ACRONYMS — fully automatic
# No manual list. Uses syllable structure to decide: spell out vs. speak as word.
# GPU  → no vowels → "G P U"
# BERT → has vowels, pronounceable → "Bert"
# NASA → has vowels, pronounceable → "Nasa"
# LLMs → no vowels + plural → "L L M s"
# ══════════════════════════════════════════════════════════════════════════════

# Tiny list: only cases where automatic detection gives wrong result
# (e.g. "AI" is pronounceable as "eye" but should be "A I")
_ACRONYM_EXPANSIONS = {
    "NLP": "natural language processing",
    "ML":  "machine learning",
    "AI":  "artificial intelligence",
    "CV":  "computer vision",
    "RL":  "reinforcement learning",
    "TTS": "text to speech",
    "ASR": "automatic speech recognition",
    "MOS": "mean opinion score",
    "WER": "word error rate",
    "CER": "character error rate",
}

_VOWELS = set("AEIOU")


def _syllable_score(word: str) -> float:
    """
    How pronounceable is this uppercase string as a word?
    0.0 = definitely spell out (CNN, LLM, GPU)
    1.0 = clearly a word (NASA, BERT, CLIP)
    """
    w = word.upper()
    if not w: return 0.0
    vowel_count = sum(1 for c in w if c in _VOWELS)
    if vowel_count == 0: return 0.0
    vowel_ratio = vowel_count / len(w)
    max_run = current_run = 0
    for c in w:
        if c not in _VOWELS:
            current_run += 1
            max_run = max(max_run, current_run)
        else:
            current_run = 0
    run_penalty  = max(0, max_run - 2) * 0.3
    ratio_score  = 1.0 - abs(vowel_ratio - 0.35) * 2
    return max(0.0, ratio_score - run_penalty)


def _speak_caps_word(word: str) -> str:
    """Automatically decide: speak as word vs. spell out."""
    # Detect plural: LLMs, GPUs
    is_plural = (len(word) > 2 and word[-1] == "s" and word[:-1].isupper())
    base = word[:-1] if is_plural else word

    if len(base) <= 2:
        return " ".join(base) + (" s" if is_plural else "")
    if len(base) > 6:
        return word.capitalize()

    if _syllable_score(base) > 0.35:
        result = base.capitalize()   # NASA → Nasa
    else:
        result = " ".join(base)      # LLM → L L M

    return result + (" s" if is_plural else "")


def _expand_acronyms(text: str) -> str:
    # Known expansions first
    for acr, exp in _ACRONYM_EXPANSIONS.items():
        text = re.sub(rf"\b{re.escape(acr)}s\b", exp + "s", text)
        text = re.sub(rf"\b{re.escape(acr)}\b",  exp,       text)
    # Automatic handling of all remaining ALL-CAPS words
    text = re.sub(r"\b[A-Z]{2,8}s?\b", lambda m: _speak_caps_word(m.group(0)), text)
    return text


# ══════════════════════════════════════════════════════════════════════════════
# 11. ABBREVIATIONS
# ══════════════════════════════════════════════════════════════════════════════

_ABBREVS = {
    r"\be\.g\.":   "for example",
    r"\bi\.e\.":   "that is",
    r"\betc\.":    "and so on",
    r"\bvs\.":     "versus",
    r"\bcf\.":     "compare",
    r"\bapprox\.": "approximately",
    r"\bDr\.":     "Doctor",
    r"\bProf\.":   "Professor",
    r"\bMr\.":     "Mister",
    r"\bMrs\.":    "Misses",
    r"\bMs\.":     "Miss",
    r"\bFig\.":    "Figure",
    r"\bEq\.":     "Equation",
    r"\bSec\.":    "Section",
    r"\bCh\.":     "Chapter",
    r"\bpp\.":     "pages",
    r"\bp\.":      "page",
    r"\bvol\.":    "volume",
    r"\bno\.":     "number",
    r"\bet al\.":  "and colleagues",
    r"\s*&\s*":    " and ",
    r"\bw/o\b":    "without",
    r"\bw/\b":     "with",
    r"\bre:\b":    "regarding",
}

def _expand_abbreviations(text: str) -> str:
    for pat, rep in _ABBREVS.items():
        text = re.sub(pat, rep, text, flags=re.IGNORECASE)
    return text


def _protect_literals(text: str):
    """
    Temporarily protect fragments that should not be verbalized/transformed
    (URLs, emails, explicit file paths).
    """
    protected = []

    def keep(m):
        idx = len(protected)
        protected.append(m.group(0))
        return f"<<<LIT{idx}>>>"

    patterns = [
        r"https?://[^\s]+",
        r"www\.[^\s]+",
        r"\b[\w.+-]+@[\w.-]+\.[A-Za-z]{2,}\b",
        r"[A-Za-z]:\\(?:[^\\\s]+\\)+[^\\\s]+",
        r"/(?:[^\s/]+/)+[^\s/]+",
    ]
    for pat in patterns:
        text = re.sub(pat, keep, text)
    return text, protected


def _restore_literals(text: str, protected) -> str:
    for i, raw in enumerate(protected):
        text = text.replace(f"<<<LIT{i}>>>", raw)
    return text


# ══════════════════════════════════════════════════════════════════════════════
# 12. LISTS & BULLETS
# ══════════════════════════════════════════════════════════════════════════════

def _convert_lists(text: str) -> str:
    """Convert bullet points and numbered lists to prose sentences."""
    text = re.sub(r"(^|\n)\s*[-•·▪▫◦✓✗]\s*", r"\1. ", text)
    text = re.sub(r"\n\s*\d+[.)]\s*",     ". ", text)
    return text


# ══════════════════════════════════════════════════════════════════════════════
# 13. UNITS
# Pattern-based: number + known suffix → spoken form.
# To add a new unit: add one line to _UNIT_MAP. Nothing else to change.
# Order matters: longer suffixes must come before shorter ones.
# ══════════════════════════════════════════════════════════════════════════════

_UNIT_MAP = [
    # Time — longer first
    ("ms",    "milliseconds"),
    ("min",   "minutes"),
    ("hrs",   "hours"),
    ("hr",    "hours"),
    ("s",     "seconds"),       # after ms
    ("h",     "hours"),         # after hrs
    # Data
    ("GB",    "gigabytes"),
    ("MB",    "megabytes"),
    ("KB",    "kilobytes"),
    ("TB",    "terabytes"),
    # Frequency
    ("GHz",   "gigahertz"),
    ("MHz",   "megahertz"),
    ("kHz",   "kilohertz"),
    ("Hz",    "hertz"),
    # Network / compute
    ("Gbps",  "gigabits per second"),
    ("Mbps",  "megabits per second"),
    ("kbps",  "kilobits per second"),
    ("bps",   "bits per second"),
    ("fps",   "frames per second"),
    ("TFLOPS","teraflops"),
    ("GFLOPS","gigaflops"),
    # Display
    ("px",    "pixels"),
    ("dB",    "decibels"),
    # Energy / power
    ("kWh",   "kilowatt hours"),
    ("Wh",    "watt hours"),
    ("W",     "watts"),
    # Distance
    ("km",    "kilometers"),
    ("cm",    "centimeters"),
    ("mm",    "millimeters"),
    ("mph",   "miles per hour"),
    ("m",     "meters"),        # after km/cm/mm
    # Speed
    ("Gbps",  "gigabits per second"),
]

def _expand_units(text: str) -> str:
    """Convert number+unit to spoken form. Extend _UNIT_MAP to add new units."""
    for suffix, spoken in _UNIT_MAP:
        text = re.sub(
            r"\b(\d+(?:\.\d+)?)" + re.escape(suffix) + r"(?!\w)",
            lambda m, sp=spoken: _n2w_decimal(m.group(1)) + " " + sp,
            text
        )
    return text


# ══════════════════════════════════════════════════════════════════════════════
# 14. MODEL NAMES
# GPT-4 → G P T four   (uppercase letters + hyphen + digit)
# ══════════════════════════════════════════════════════════════════════════════

def _fix_model_names(text: str) -> str:
    text = re.sub(r"([A-Z][A-Za-z0-9]+)\*", r"\1", text)  # strip asterisks
    text = re.sub(r"\b([A-Z][A-Za-z0-9]{1,8})-(\d)\b",
                  lambda m: m.group(1) + " " + _n2w(m.group(2)), text)
    return text


# ══════════════════════════════════════════════════════════════════════════════
# 15. NUMBERS
# Runs AFTER units, ranges, model names — so those don't get double-processed.
# ══════════════════════════════════════════════════════════════════════════════

def _expand_numbers(text: str) -> str:
    # Scale shorthands: 70B, 1.5M, 32K, >1T
    def scale(m, word):
        n = m.group(1).lstrip("~>< ")
        return _n2w_decimal(n) + " " + word
    text = re.sub(r"[~>]?(\d+(?:\.\d+)?)\s*[Tt](?:rillion)?(?:est\.?)?\b", lambda m: scale(m,"trillion"), text)
    text = re.sub(r"[~>]?(\d+(?:\.\d+)?)\s*[Bb](?:illion)?\b",             lambda m: scale(m,"billion"),  text)
    text = re.sub(r"[~>]?(\d+(?:\.\d+)?)\s*[Mm](?:illion)?\b",             lambda m: scale(m,"million"),  text)
    text = re.sub(r"[~>]?(\d+(?:\.\d+)?)\s*[Kk](?:ilo)?\b",               lambda m: scale(m,"thousand"), text)

    # Multipliers: 32x → thirty-two times
    text = re.sub(r"\b(\d+)x\b", lambda m: _n2w(m.group(1)) + " times", text)

    # Percent: 94.3% → ninety-four point three percent
    text = re.sub(r"\b(\d+(?:\.\d+)?)\s*%",
        lambda m: _n2w_decimal(m.group(1)) + " percent", text)

    # Ordinals: 1st, 2nd, 3rd, 4th
    text = re.sub(r"\b(\d+)(st|nd|rd|th)\b",
                  lambda m: _ordinal(int(m.group(1))), text, flags=re.I)

    # Decimals: 4.7 → four point seven
    text = re.sub(r"\b(\d+)\.(\d+)\b",
        lambda m: _n2w(m.group(1)) + " point " + " ".join(_n2w(d) for d in m.group(2)), text)

    # Time: 12:30 → twelve thirty
    text = re.sub(r"\b(\d{1,2}):(\d{2})\b",
        lambda m: _n2w(m.group(1)) + (" o'clock" if int(m.group(2)) == 0
                                       else " " + _n2w(m.group(2))), text)

    # Years: 2017 → twenty seventeen
    def fmt_year(m):
        y = int(m.group(0))
        h, r = y // 100, y % 100
        return _n2w(h) + (" hundred" if r == 0
                          else " " + ("oh " + _n2w(r) if r < 10 else _n2w(r)))
    text = re.sub(r"\b(1[0-9]{3}|20[0-9]{2})\b", fmt_year, text)

    # Plain integers
    text = re.sub(r"\b(\d{1,4})\b", lambda m: _n2w(m.group(1)), text)

    return text


# ══════════════════════════════════════════════════════════════════════════════
# 16. STRUCTURAL PAUSES
# ══════════════════════════════════════════════════════════════════════════════

def _improve_pauses(text: str) -> str:
    """
    Convert structural punctuation to TTS-friendly pauses.
    Colon as list introducer → comma pause.
    Semicolon → full stop pause.
    """
    text = re.sub(r":\s+", ", ", text)
    text = re.sub(r";\s*", ". ", text)
    text = re.sub(r" {2,}", " ", text)
    return text.strip()


def _capitalize_sentence_starts(text: str) -> str:
    """Capitalize first letter after sentence boundaries."""
    parts = re.split(r'([.!?]\s+)', text)
    out = []
    for i, part in enumerate(parts):
        if i % 2 == 0:
            stripped = part.lstrip()
            if stripped:
                part = part.replace(stripped, stripped[0].upper() + stripped[1:], 1)
        out.append(part)
    return "".join(out)


# ══════════════════════════════════════════════════════════════════════════════
# 17. LONG SENTENCE SPLITTING
# Academic sentences are often 50+ words. Spoken language uses 15-20.
# Split at logical boundaries to improve TTS naturalness.
# ══════════════════════════════════════════════════════════════════════════════

def _split_long_sentences(text: str, max_words: int = 35) -> str:
    """
    Break very long sentences at natural spoken boundaries:
    - 'which' clauses
    - 'while', 'whereas', 'although' subclauses
    - ', and ', ', but ' conjunctions
    Only splits sentences longer than max_words.
    """
    sentences = re.split(r'(?<=[.!?])\s+', text)
    result = []
    for sent in sentences:
        if len(sent.split()) <= max_words:
            result.append(sent)
            continue
        # Try splitting at subclause boundaries
        split = re.sub(
            r",\s+(which|that|while|whereas|although|because|since|so that)\s+",
            lambda m: ". " + m.group(1).capitalize() + " ",
            sent, count=1
        )
        # Try splitting at ', and ' / ', but '
        if split == sent:
            split = re.sub(
                r",\s+(and|but)\s+([a-z])",
                lambda m: ". " + m.group(2).upper(),
                sent, count=1
            )
        result.append(split)
    return " ".join(result)


# ══════════════════════════════════════════════════════════════════════════════
# PROSODY — style-specific tone injection
# ══════════════════════════════════════════════════════════════════════════════

def _prosody_lecture(text: str) -> str:
    """Calm, authoritative, measured. Add structural markers."""
    sentences = re.split(r'(?<=[.!?])\s+', text)
    result = []
    for i, s in enumerate(sentences):
        # Short sentence after long one = new point, add "Now,"
        if i > 0 and len(sentences[i-1].split()) > 20 and len(s.split()) < 8:
            s = "Now, " + s[0].lower() + s[1:]
        result.append(s)
    return " ".join(result)


def _prosody_podcast(text: str) -> str:
    """Enthusiastic, warm, conversational. Break long sentences, add hooks."""
    # Break long academic sentences
    text = re.sub(r"([^.!?]{80,}),\s+(which|that|and this)\s+", r"\1. And \2 ", text)
    sentences = re.split(r'(?<=[.!?])\s+', text)
    hooks = [
        "Think about it this way.",
        "Here's the key insight.",
        "And this is where it gets really interesting.",
        "Let's unpack that for a second.",
    ]
    result = []
    hook_i = 0
    for i, s in enumerate(sentences):
        if i > 0 and i % 4 == 0 and len(s.split()) > 10 and hook_i < len(hooks):
            result.append(hooks[hook_i]); hook_i += 1
        s = re.sub(r"\bHowever,?\b",       "But here's the thing,",        s, count=1)
        s = re.sub(r"\bFurthermore,?\b",   "On top of that,",              s, count=1)
        s = re.sub(r"\bIn conclusion,?\b", "So, to wrap this up,",         s, count=1)
        s = re.sub(r"\bIn summary,?\b",    "So, the big picture is this,", s, count=1)
        s = re.sub(r"\bNevertheless,?\b",  "Still,",                       s, count=1)
        result.append(s)
    return " ".join(result)


def _prosody_audiobook(text: str) -> str:
    """Rich, immersive, narrative. Gentle pacing."""
    sentences = re.split(r'(?<=[.!?])\s+', text)
    result = []
    for i, s in enumerate(sentences):
        s = re.sub(r"^((?:In|At|By|Through|With|Despite)\s+[^,]{10,40}),?\s+", r"\1, ", s)
        result.append(s)
    return " ".join(result)


def _prosody_news(text: str) -> str:
    """Neutral, direct, punchy. Short sentences preferred."""
    text = re.sub(r"([^.!?]{80,}),\s+(which|that)\s+", r"\1. It ", text)
    return text


def _prosody_calm(text: str) -> str:
    """Gentle, slow, soothing. Soft pauses everywhere."""
    text = re.sub(r"\bcrucially\b",     "gently",       text, flags=re.I)
    text = re.sub(r"\bdramatically\b",  "gradually",    text, flags=re.I)
    text = re.sub(r"\bfundamentally\b", "at its heart", text, flags=re.I)
    text = re.sub(r"!", ".", text)
    return " ... ".join(re.split(r'(?<=[.?])\s+', text))


_PROSODY_FN = {
    "lecture":   _prosody_lecture,
    "podcast":   _prosody_podcast,
    "audiobook": _prosody_audiobook,
    "news":      _prosody_news,
    "calm":      _prosody_calm,
}

STYLE_MODEL_PARAMS = {
    "lecture":   dict(exaggeration=0.3,  cfg_weight=0.6, pause_ms=400, f5_nfe=32),
    "podcast":   dict(exaggeration=0.8,  cfg_weight=0.5, pause_ms=300, f5_nfe=32),
    "audiobook": dict(exaggeration=0.6,  cfg_weight=0.6, pause_ms=450, f5_nfe=32),
    "news":      dict(exaggeration=0.2,  cfg_weight=0.7, pause_ms=250, f5_nfe=24),
    "calm":      dict(exaggeration=0.15, cfg_weight=0.5, pause_ms=600, f5_nfe=24),
}

_TEMPLATES = {
    "lecture":   ("Welcome. In this section, we will explore the following topic. ",
                  " That concludes this section. Thank you for your attention."),
    "podcast":   ("Hey, welcome back! Today we're diving into something really fascinating. ",
                  " And that is a wrap for today. Thanks so much for listening."),
    "audiobook": ("", ""),
    "news":      ("Here is today's story. ", ""),
    "calm":      ("Take a breath, and let us begin. ",
                  " And there we have it. Take your time with these ideas."),
}


# ══════════════════════════════════════════════════════════════════════════════
# PUBLIC API
# ══════════════════════════════════════════════════════════════════════════════

def adapt_text(
    text: str,
    language: str = "en",
    style: str = "lecture",
    include_template: bool = False,
) -> str:
    """
    Transform written academic/technical text into natural spoken English.
    """
    if not text:
        return ""

    # 1. Convert list markers while line breaks still exist.
    text = _convert_lists(text)

    # 2. Paragraph structure
    text = _handle_paragraphs(text)

    # 3. Symbol cleanup
    text = _clean_symbols(text)

    # Protect URL/email/path literals before aggressive normalization.
    text, protected_literals = _protect_literals(text)

    # 4. Parenthetical dashes → commas
    text = _handle_parenthetical_dashes(text)

    # 5. Numbered headings
    text = _handle_headings(text)

    # 6. Remove citations & footnotes
    text = _remove_citations(text)

    # 7. Table rows → spoken sentences
    text = _clean_table_rows(text)

    # 8. Formulas → spoken (before numbers, so 1e-5 is caught here)
    text = _expand_formulas(text)

    # 9. Ranges (before units and numbers, so 10-100 is caught here)
    text = _expand_ranges(text)

    # 10. Slashes
    text = _resolve_slashes(text)

    # 11. Model names FIRST (GPT-4 → GPT four, before acronym expansion splits GPT)
    text = _fix_model_names(text)

    # 12. Acronyms
    text = _expand_acronyms(text)

    # 13. Abbreviations
    text = _expand_abbreviations(text)

    # 14. Units (before plain numbers, so 32ms is caught before 32 becomes thirty-two)
    text = _expand_units(text)

    # 15. Numbers
    text = _expand_numbers(text)

    # 16. Structural pauses
    text = _improve_pauses(text)
    text = _capitalize_sentence_starts(text)

    # 17. Split long sentences
    text = _split_long_sentences(text)

    # 18. Prosody
    text = _PROSODY_FN.get(style, _prosody_lecture)(text)

    # 19. Optional style template (disabled by default for text fidelity)
    if include_template:
        intro, outro = _TEMPLATES.get(style, _TEMPLATES["lecture"])
        text = intro + text + outro

    # Final cleanup
    text = re.sub(r" {2,}", " ", text)
    text = re.sub(r"\s([,;:.!?])", r"\1", text)
    text = re.sub(r",{2,}", ",", text)
    text = re.sub(r"\.{2,}", ".", text)
    text = _restore_literals(text, protected_literals)
    return text.strip()
