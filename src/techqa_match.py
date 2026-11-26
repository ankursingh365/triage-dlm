"""
TechQA correctness - `techqa_match` (Phase T, step T6a)
=======================================================

    from src import techqa_match as tm
    v = tm.match(item, answer)      # item: one TechQA JSONL row; answer: the scored text
    v.correct, v.rule, v.reason     # True/False, "term"/"number"/"code", a REASONS key

Decides whether a model's answer to a TechQA item is correct. Nothing else in
the project decides that for TechQA. The interleaving test (gate 2) stays in
`src/gold_match.py`, unchanged.

Why a matcher of its own
------------------------
`gold_match.normalise` turns punctuation into spaces and deletes a/an/the. That
suits names and phrases, but it breaks numbers and code: "-273.15" becomes
"273 15", "[1, 4, 9]" and "(1, 4, 9)" become the same "1 4 9", and "12,500" and
"12500" never match each other (the Phase T plan, "Risks found in the code").
TechQA has three kinds of answer, and each gets a rule of its own.

What "correct" means
--------------------
The answer states the official answer. This is the rule Ankur applied to his
own answers in T5 Phase 2 (mark c: "the official answer or one of its listed
forms, ignoring capitals, punctuation and a / an / the; for a number: rounded
half-up to the decimals of the official answer, in the unit the question asks
for, it equals it"), made mechanical for answers that are a phrase or a
sentence. Every answer is first cleaned exactly as the pipeline scores it: cut
at the first control token <|...|>, then stripped (`clean`, the same rule as
`gold_match.clean_answer`). An empty answer is wrong.

TERM (grounded items; also the three grounded items whose answer is a number
written as text, which are matched as text, exactly, with no tolerance)
    Correct when one of the item's accepted forms appears in the answer as a
    whole phrase: its words, in order and next to each other. Both sides are
    folded first (`term_tokens`):
      * LaTeX and markdown wrappers dropped; superscripts written as ^n;
      * Unicode compatibility forms unified (NFKC); capitals ignored; accents
        dropped (an o with an umlaut reads as o);
      * a single Greek letter read as its name (the letter beta, a hyphen and
        "oxidation" read as "beta oxidation"); a Greek word is left as it is;
      * apostrophes deleted (Bernoulli's = Bernoullis); a comma between digit
        groups deleted (1,024 = 1024); a full stop kept only between digits;
        every other punctuation mark separates words;
      * the words "the" and "an" dropped, and "a" when it is written in lower
        case and another word follows it ("vitamin A" keeps its A).
    A hyphenated form also matches with its hyphens closed up, on both sides:
    "co-enzyme" = "coenzyme".

NUMBER (computed items)
    1. Every number in the answer is read (`numbers_in`): digits with an
       optional decimal part, commas between groups of three, an exponent
       (1.2e3, 1.2 x 10^3), and a sign only where a sign can stand. A number
       glued to a letter, a slash, a caret or a range dash is not read
       ("CO2", "2nd", "3/4", "5-10"), nor an uncertainty after +/- (the unit
       after "12.5 +/- 0.1 kJ" is 12.5's), nor an operand of a product or a
       quotient (the 2, 4.18 and 10 of "2 x 4.18 x 10 = 83.6"; the 150 and
       2.5 of "150 / 2.5 = 60").
    2. Each number is classed by the text that follows it:
         asked  the item's own unit, written as in one of its accepted forms
                (the gold forms written at T3c), or as its unit field, or in
                one of four fixed variants: a slash as a negative power
                (kJ/mol = kJ mol^-1), micro as u (us), "per cent" for
                "percent", and a plural s optional on a word;
         other  another unit, from a closed table (`UNIT_SYMBOLS`,
                `UNIT_WORDS`); such a number is never the answer - "12.5 J"
                does not answer a question asked in kilojoules;
         bare   no unit (writing the unit is optional, as in T5).
    3. The stated number is the LAST number in the asked unit; if there is
       none, the LAST bare number. ("The last number" is the usual reading of a
       worked answer such as "Q = m c dT = 83.6".)
    4. Correct when the stated number, rounded half-up to the decimals of the
       official answer, equals it. No unit is ever converted.

CODE (executed items)
    Correct when the printed output appears in the answer exactly: same
    characters, same capitals, same punctuation. Whitespace next to a
    punctuation mark is ignored and runs of whitespace count as one space, so
    "[1,4,9]" = "[1, 4, 9]". The output must stand on its own: no letter or
    digit glued to either end, and a number must not continue ("15" is not in
    "150", "15.5", "-15" or "15,000").

Frozen
------
Written on 2026-10-25, before any model had answered any TechQA item. Its code
digest (sha256 of the text with CRLF as LF and trailing newlines removed) is
pinned in claude/stepT6-preregistration.md, and step T6b checks it before it
generates. A change is a new VERSION, and T6c's LOCK then runs again on answers
that version was not built on.

Nothing here reads a model output other than the answer it is given.
"""

import re
import unicodedata
from dataclasses import dataclass
from decimal import ROUND_HALF_UP, Decimal, localcontext
from typing import Dict, List, Optional, Sequence, Tuple

VERSION = "techqa-match/1"

RULE_OF_TYPE = {"term": "term", "number": "number", "code_output": "code"}

REASONS: Dict[str, str] = {
    "empty": "the answer is empty once cleaned",
    "term.match": "an accepted form appears in the answer as a whole phrase",
    "term.none": "no accepted form appears in the answer",
    "number.asked": "the last number in the asked unit rounds to the official answer",
    "number.bare": "no number carries the asked unit; the last bare number rounds to it",
    "number.value": "the stated number does not round to the official answer",
    "number.none": "the answer states no number in the asked unit or without a unit",
    "code.match": "the printed output appears in the answer",
    "code.none": "the printed output does not appear in the answer",
}


@dataclass(frozen=True)
class Verdict:
    correct: bool
    rule: str            # "term" | "number" | "code"
    reason: str          # a key of REASONS
    span: str = ""       # the part of the answer that decided; audit only - it can
                         # hold a gold, so no report before T6c's seal prints it


# ===========================================================================
# Shared folds
# ===========================================================================

SPECIAL_RE = re.compile(r"<\|[^|]*\|>")


def clean(text: str) -> str:
    """The answer as scored: cut at the first control token, stripped.
    The same rule as `gold_match.clean_answer` (tested against it)."""
    text = str(text)
    first = SPECIAL_RE.search(text)
    return (text[: first.start()] if first else text).strip()


_SUPER = {"\u2070": "0", "\u00b9": "1", "\u00b2": "2", "\u00b3": "3", "\u2074": "4",
          "\u2075": "5", "\u2076": "6", "\u2077": "7", "\u2078": "8", "\u2079": "9",
          "\u207a": "+", "\u207b": "-"}
_SUPER_RE = re.compile("[" + "".join(_SUPER) + "]+")


def superscripts(text: str) -> str:
    """'10' followed by superscript 4 -> '10^4'; 'm' + superscript 2 -> 'm^2'.
    Must run before NFKC, which would turn a superscript 4 into a plain 4."""
    return _SUPER_RE.sub(lambda m: "^" + "".join(_SUPER[c] for c in m.group(0)), text)


GREEK_NAMES = {
    "\u03b1": "alpha", "\u03b2": "beta", "\u03b3": "gamma", "\u03b4": "delta",
    "\u03b5": "epsilon", "\u03b6": "zeta", "\u03b7": "eta", "\u03b8": "theta",
    "\u03b9": "iota", "\u03ba": "kappa", "\u03bb": "lambda", "\u03bc": "mu",
    "\u03bd": "nu", "\u03be": "xi", "\u03bf": "omicron", "\u03c0": "pi",
    "\u03c1": "rho", "\u03c3": "sigma", "\u03c2": "sigma", "\u03c4": "tau",
    "\u03c5": "upsilon", "\u03c6": "phi", "\u03d5": "phi", "\u03c7": "chi",
    "\u03c8": "psi", "\u03c9": "omega"}
_LATEX_GREEK = {name: ch for ch, name in GREEK_NAMES.items() if ch not in ("\u03c2", "\u03d5")}

_LATEX_WRAP_RE = re.compile(
    r"\\(?:text|mathrm|mathit|mathbf|mathsf|textbf|textit|textrm|operatorname|boxed|"
    r"displaystyle|mbox|hbox)\s*\{([^{}]*)\}")


def latex_fold(text: str) -> str:
    """Drop the LaTeX and markdown a model may wrap an answer in. Used by the term
    and number rules, never by the code rule."""
    t = str(text)
    for _ in range(4):                                   # nested wrappers
        t2 = _LATEX_WRAP_RE.sub(r"\1", t)
        if t2 == t:
            break
        t = t2
    t = re.sub(r"\\frac\s*\{([^{}]*)\}\s*\{([^{}]*)\}", r"(\1)/(\2)", t)
    t = re.sub(r"\^\s*\{?\s*\\circ\s*\}?", "\u00b0", t)
    t = re.sub(r"\\(?:circ|degree)\b", "\u00b0", t)
    t = re.sub(r"\\(?:times)\b", "\u00d7", t)
    t = re.sub(r"\\(?:cdot)\b", "\u00b7", t)
    t = re.sub(r"\\(?:approx)\b", "\u2248", t)
    t = t.replace("\\%", "%").replace("\\AA", "\u00c5").replace("\\Omega", "\u03a9")
    t = re.sub(r"\\(alpha|beta|gamma|delta|epsilon|zeta|eta|theta|iota|kappa|lambda|mu|"
               r"nu|xi|omicron|pi|rho|sigma|tau|upsilon|phi|chi|psi|omega)\b",
               lambda m: _LATEX_GREEK[m.group(1)], t)
    t = re.sub(r"\\left|\\right", "", t)
    t = re.sub(r"\\[,;:! ]", " ", t)
    t = re.sub(r"\\[()\[\]]", " ", t)
    t = re.sub(r"\^\s*\{([^{}]*)\}", r"^\1", t)
    t = re.sub(r"_\s*\{([^{}]*)\}", r"_\1", t)
    t = t.replace("$", " ").replace("{", " ").replace("}", " ")
    # markdown emphasis in pairs: **x**, __x__, *x* (a lone * or ** stays, as in
    # 2 * 3, kg*m or 10**3)
    t = re.sub(r"\*\*(?=\S)(.+?)(?<=\S)\*\*", r" \1 ", t)
    t = re.sub(r"__(?=\S)(.+?)(?<=\S)__", r" \1 ", t)
    t = re.sub(r"(?<![\w*])\*(?=[^\s*])(.+?)(?<=[^\s*])\*(?![\w*])", r" \1 ", t)
    return t


def strip_marks(text: str) -> str:
    """Accents dropped: NFKD, combining marks removed, NFC."""
    d = unicodedata.normalize("NFKD", text)
    return unicodedata.normalize("NFC", "".join(c for c in d if not unicodedata.combining(c)))


def code_digest_of(data: bytes) -> str:
    """sha256 of a text file with CRLF as LF and trailing newlines removed - the
    same on Windows and Linux (the T5 tool's `code_digest`)."""
    import hashlib
    text = data.decode("utf-8").replace("\r\n", "\n").rstrip("\n")
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


# ===========================================================================
# TERM
# ===========================================================================

APOSTROPHES = "'\u2019\u2018\u02bc\u0060\u00b4\u2032"
HYPHENS = "-\u2010\u2011\u2012\u2013\u2014\u2212"
_GREEK_RUN = "\u0370-\u03ff\u1f00-\u1fff"
_ISOLATED_GREEK_RE = re.compile(
    rf"(?<![{_GREEK_RUN}])([\u03b1-\u03c9\u03c2\u03d5])(?![{_GREEK_RUN}])")
_THOUSANDS_RE = re.compile(r"(?<=\d),(?=\d{3}(?!\d))")
# A word: letters and digits, with a full stop allowed between two digits, and
# trailing + or # kept (C++, C#, Na+).
_TOKEN_RE = re.compile(r"(?:[^\W_]|(?<=\d)\.(?=\d))+[+#]*")


def term_tokens(text: str, close_hyphens: bool = False) -> List[str]:
    """The folded words of a text, in order (see TERM in the module docstring)."""
    t = superscripts(latex_fold(text))
    t = unicodedata.normalize("NFKC", t)
    t = strip_marks(t)
    if close_hyphens:
        for h in HYPHENS:
            t = t.replace(h, "")
    for a in APOSTROPHES:
        t = t.replace(a, "")
    t = _THOUSANDS_RE.sub("", t)
    raws = [m.group(0) for m in _TOKEN_RE.finditer(t)]
    out: List[str] = []
    for i, raw in enumerate(raws):
        low = raw.casefold()
        if low in ("the", "an"):
            continue
        if raw == "a" and i + 1 < len(raws):
            continue                    # an article stands before a word; "vitamin a" keeps it
        low = _ISOLATED_GREEK_RE.sub(lambda g: " " + GREEK_NAMES[g.group(1)] + " ", low)
        out.extend(low.split())
    return out


def _contains(hay: Sequence[str], needle: Sequence[str]) -> bool:
    n = len(needle)
    if n == 0 or n > len(hay):
        return False
    return any(list(hay[i:i + n]) == list(needle) for i in range(len(hay) - n + 1))


def _has_hyphen(text: str) -> bool:
    return any(h in text for h in HYPHENS)


def match_term(golds: Sequence[str], answer: str) -> Verdict:
    spaced = term_tokens(answer)
    closed = term_tokens(answer, close_hyphens=True)
    for g in golds:
        gs = term_tokens(g)
        if gs and _contains(spaced, gs):
            return Verdict(True, "term", "term.match", g)
        if _has_hyphen(g) or _has_hyphen(answer):
            gc = term_tokens(g, close_hyphens=True)
            if gc and _contains(closed, gc):
                return Verdict(True, "term", "term.match", g)
    return Verdict(False, "term", "term.none")


# ===========================================================================
# NUMBER
# ===========================================================================

def decimals_of(tolerance: float) -> int:
    """A tolerance of half a unit in the last place: 0.5 -> 0, 0.05 -> 1, ...
    (the T5 tool's rule). Anything else is refused."""
    t = Decimal(repr(float(tolerance)))
    two = (t * 2).normalize()
    if two.as_tuple().digits != (1,):
        raise ValueError(f"tolerance {tolerance!r} is not half a unit in a decimal place")
    return max(0, -two.as_tuple().exponent)


def round_half_up(value: Decimal, decimals: int) -> Decimal:
    with localcontext() as ctx:
        ctx.prec = 80
        return value.quantize(Decimal(1).scaleb(-decimals), rounding=ROUND_HALF_UP)


# ---- the closed unit table: other units, so that a number carrying one is not
#      taken for the answer. Symbols are matched with their capitals; words in
#      any case, with or without a plural s.
SI_PREFIXES = ("T", "G", "M", "k", "h", "da", "d", "c", "m", "\u03bc", "u", "n", "p")
BYTE_PREFIXES = SI_PREFIXES + ("K", "Ki", "Mi", "Gi", "Ti")
SYMBOL_BASES = ("m", "g", "s", "A", "K", "mol", "cd", "Hz", "N", "Pa", "J", "W", "C",
                "V", "F", "\u03a9", "S", "T", "Wb", "H", "lm", "lx", "Bq", "Gy", "Sv",
                "kat", "L", "l", "eV", "bar", "rad", "Wh", "cal", "Da")
BYTE_BASES = ("B", "bit", "b")
OTHER_SYMBOLS = ("%", "\u2030", "\u00b0", "\u00b0C", "\u00b0F", "\u00c5", "min", "h", "hr",
                 "hrs", "d", "yr", "yrs", "ppm", "ppb", "rpm", "mmHg", "psi", "atm", "bps",
                 "kbps", "Mbps", "Gbps", "ft", "mi", "mph", "lb", "lbs", "oz", "t", "M", "mM",
                 "\u03bcM", "nM", "dB", "kWh", "MWh", "GWh", "mAh", "Ah", "AU", "ly", "pc")


def _symbol_atoms() -> List[str]:
    atoms = set(OTHER_SYMBOLS)
    for base in SYMBOL_BASES:
        atoms.add(base)
        atoms.update(p + base for p in SI_PREFIXES)
    for base in BYTE_BASES:
        if base != "b":
            atoms.add(base)
        atoms.update(p + base for p in BYTE_PREFIXES)
    return sorted(atoms, key=lambda a: (-len(a), a))


UNIT_SYMBOLS: Tuple[str, ...] = tuple(_symbol_atoms())

WORD_PREFIXES = ("tera", "giga", "mega", "kilo", "hecto", "deca", "deci", "centi", "milli",
                 "micro", "nano", "pico", "kibi", "mebi", "gibi", "tebi")
WORD_BASES = ("joule", "watt", "newton", "pascal", "gram", "gramme", "metre", "second",
              "minute", "hour", "day", "week", "year", "mole", "litre", "byte", "bit", "hertz",
              "gray", "sievert", "katal", "volt", "ampere", "amp", "coulomb", "kelvin", "tesla",
              "ohm", "farad", "henry", "siemens", "becquerel", "lumen", "lux", "radian",
              "degree", "electronvolt", "electron volt", "calorie", "tonne", "ton", "bar",
              "atmosphere", "angstrom", "dalton", "percent", "per cent", "foot", "feet", "mile",
              "pound", "ounce", "molar")
UNIT_WORDS: Tuple[str, ...] = WORD_BASES

_SYMBOL_ALT = "|".join(re.escape(a) for a in UNIT_SYMBOLS)
_WORD_ONE = (r"(?:(?:square|cubic|sq)\s+)?(?:" + "|".join(WORD_PREFIXES) + r")?(?:"
             + "|".join(re.escape(w) for w in sorted(WORD_BASES, key=len, reverse=True))
             + r")(?:e?s)?")
# One unit expression: symbols joined by / * or a space with a power, or words
# joined by "per" - e.g. km/h, kg*m/s^2, J/(kg*K), m s-1, metres per second.
_SYM_ATOM = r"(?:" + _SYMBOL_ALT + r")(?:-?\d)?"
_SYM_EXPR = (r"\(?" + _SYM_ATOM
             + r"(?:\s*[/*]\s*\(?\s*(?:\d+\s*)?" + _SYM_ATOM + r"\s*\)?"   # /h, *m, /(kg*K), /100 km
             + r"|\s+(?:" + _SYMBOL_ALT + r")-\d)*")                         # " s-1": m s^-1
_WORD_EXPR = _WORD_ONE + r"(?:\s+per\s+" + _WORD_ONE + r")?"
# A unit ends at the end, at whitespace, at closing punctuation, or at a full
# stop that does not continue a word. Not at / * ^ - or a letter or digit.
UNIT_END = r"(?=$|[\s,;:!?)\]}\"'`\u2019\u201d]|\.(?!\w))"
_OTHER_SYM_RE = re.compile(r"\s*(?:" + _SYM_EXPR + r")" + UNIT_END)
_OTHER_WORD_RE = re.compile(r"\s*(?:" + _WORD_EXPR + r")" + UNIT_END, re.I)


_METER_RE = re.compile(r"(?i)(met|lit)(er)(?=s?\b)")


def unit_fold(text: str) -> str:
    """Notation folded before unit matching, on the answer and on the forms alike:
    m^2 = m2, the middle dot = *, no spaces around * or /, meter = metre,
    liter = litre (case is kept)."""
    t = re.sub(r"\^(?=-?\d)", "", text)
    t = re.sub(r"[\u00b7\u22c5\u2219]", "*", t)
    t = re.sub(r"\s*\*\s*", "*", t)
    t = re.sub(r"\s*/\s*", "/", t)
    return _METER_RE.sub(lambda m: m.group(1) + ("re" if m.group(2) == "er" else "RE"), t)


def _is_word_spelling(s: str) -> bool:
    return re.search(r"[a-z]{3,}", s) is not None


def _spelling_regex(spelling: str) -> "re.Pattern":
    body = unit_fold(unicodedata.normalize("NFKC", superscripts(spelling)).strip())
    words = body.split()
    if _is_word_spelling(body):
        parts = [re.escape(w[:-1]) + "s?" if w.isalpha() and w.lower().endswith("s") and len(w) > 3
                 else re.escape(w) for w in words]
        flags = re.I
    else:
        parts = [re.escape(w) for w in words]
        flags = 0
    return re.compile(r"\s*" + r"\s*".join(parts) + UNIT_END, flags)


_NUMBER_IN_FORM_RE = re.compile(r"\d{1,3}(?:,\d{3})+(?:\.\d+)?|\d+(?:\.\d+)?")


def spellings(item: dict) -> Tuple[List[str], List[str]]:
    """The item's own ways of writing its unit, read off its gold forms:
    (after the number, before the number), e.g. ([" kJ", " kilojoules"], []).
    Added to them: the unit field itself; "per cent" beside "percent"; micro
    written as u (us for the micro-second symbol); and, for a unit with one
    slash, the same unit with a negative power (kJ/mol = kJ mol^-1)."""
    right: List[str] = []
    left: List[str] = []
    for g in item.get("gold_answers") or []:
        m = _NUMBER_IN_FORM_RE.search(g)
        if not m:
            continue
        pre, post = g[: m.start()], g[m.end():]
        if post.strip() and post not in right:
            right.append(post)
        if pre.strip() and pre not in left:
            left.append(pre)
    unit = (item.get("unit") or "").strip()
    if unit and not any(r.strip() == unit for r in right):
        right.append(" " + unit)
    if any(r.strip().casefold() == "percent" for r in right) and " per cent" not in right:
        right.append(" per cent")
    extra = []
    for r in right:
        s = r.strip()
        # micro written as u: "\u00b5s" -> "us", "\u00b5kat" -> "ukat"
        if s[:1] in ("\u00b5", "\u03bc") and len(s) > 1 and not re.search(r"\s", s):
            extra.append(" u" + s[1:])
        # one slash and no space: "kJ/mol" -> "kJ mol^-1", "kJ*mol^-1", "kJmol^-1"
        m = re.fullmatch(r"([^/\s]+)/([^/\s\d^]+)(?:\^?(\d))?", s)
        if m:
            num, den, power = m.group(1), m.group(2), m.group(3) or "1"
            for sep in (" ", "*", ""):
                extra.append(f" {num}{sep}{den}^-{power}")
    for e in extra:
        if e not in right:
            right.append(e)
    return right, left


@dataclass(frozen=True)
class Number:
    value: Decimal
    start: int
    end: int
    raw: str
    kind: str            # "asked" | "other" | "bare"


_NUMBER_RE = re.compile(
    r"(?P<sign>[-+])?"
    r"(?P<mant>\d{1,3}(?:,\d{3})+(?:\.\d+)?|\d+(?:\.\d+)?|\.\d+)"
    r"(?P<exp>[eE][-+]?\d+(?![\w.])"
    r"|\s*[x\u00d7*\u00b7]\s*10\s*(?:\^|\*\*)\s*[-+]?\d+)?")
_SIGN_AFTER = set(" \t\n([{=:;,\u2248~<>\u2264\u2265\u00d7*/")


_DASH_SIGN_RE = re.compile(r"(?:^|(?<=[\s(\[{=:\u2248~]))[\u2012\u2013\u2014\ufe63](?=\.?\d)")
_PM = r"(?:\u00b1|\+/-|\+-)"
_PLUS_MINUS_BEFORE_RE = re.compile(_PM + r"\s*$")
_PLUS_MINUS_AFTER_RE = re.compile(r"^\s*" + _PM + r"\s*(?:\d+(?:\.\d+)?|\.\d+)")
# An operand of a product or a quotient: x (spaced), the times sign, *, the
# middle dot, / or the division sign right before or after the number.
_OPS = "\u00d7*\u00b7\u22c5/\u00f7"
_OPERAND_BEFORE_RE = re.compile(r"(?:[" + _OPS + r"]|(?:^|[\s\d])x)\s*$")
_OPERAND_AFTER_RE = re.compile(r"\s*(?:[" + _OPS + r"]|x(?=\s*[\d.(]))")


def number_fold(text: str) -> str:
    """The answer as the number rule reads it: LaTeX and markdown dropped,
    superscripts as ^n, the minus sign (and a dash standing where a sign stands)
    as "-", digit groups split by a thin or no-break space joined, then NFKC."""
    t = superscripts(latex_fold(text))
    t = t.replace("\u2212", "-")
    t = _DASH_SIGN_RE.sub("-", t)
    t = re.sub(r"(?<=\d)[\u2009\u202f\u00a0](?=\d{3}(?!\d))", "", t)
    return unicodedata.normalize("NFKC", t)


def _value(m: "re.Match") -> Optional[Decimal]:
    mant = m.group("mant").replace(",", "")
    try:
        v = Decimal(mant)
        exp = m.group("exp")
        if exp:
            e = re.search(r"[-+]?\d+$", exp.replace(" ", ""))
            v = v.scaleb(int(e.group(0)))
        if m.group("sign") == "-":
            v = -v
        return v
    except (ArithmeticError, ValueError, AttributeError):    # DecimalException included
        return None


def numbers_in(text: str, right: Sequence[str] = (), left: Sequence[str] = ()) -> List[Number]:
    """Every number the rule reads in `text` (already `number_fold`ed), classed by
    the unit after it: the item's own (`right`, `left`), another, or none."""
    right_res = [_spelling_regex(s) for s in sorted(right, key=lambda s: -len(s.strip()))]
    left_folded = [unit_fold(unicodedata.normalize("NFKC", s)).strip() for s in left]
    out: List[Number] = []
    for m in _NUMBER_RE.finditer(text):
        s, e = m.start(), m.end()
        sign = m.group("sign")
        if sign:
            prev = text[s - 1] if s > 0 else ""
            if prev and prev not in _SIGN_AFTER:
                continue                       # "x-3", "5-10": a hyphen, not a sign
        prev = text[s - 1] if s > 0 else ""
        if prev and (prev.isalnum() or prev in "_.^/\\"):
            continue                           # CO2, v1.2, 3/4, 10^3
        if _PLUS_MINUS_BEFORE_RE.search(text[max(0, s - 6):s]):
            continue                           # the 0.1 of "12.5 +/- 0.1": an uncertainty
        if _OPERAND_BEFORE_RE.search(text, max(0, s - 8), s) or _OPERAND_AFTER_RE.match(text, e):
            continue                           # the 150 and 2.5 of "150 / 2.5 = 60": working
        if not sign and prev in HYPHENS and s >= 2 and text[s - 2].isalnum():
            continue                           # "5-10", "Co-60"
        nxt = text[e:e + 2]
        if nxt[:1] in ("/", "^", "_") or (nxt[:1] in ",." and nxt[1:2].isdigit()) \
                or (nxt[:1] in HYPHENS and nxt[1:2].isdigit()):
            continue                           # 3/4, 2^5, 5-10
        v = _value(m)
        if v is None:
            continue
        # "12.5 +/- 0.1 kJ": the unit after the uncertainty is the number's unit
        after = unit_fold(_PLUS_MINUS_AFTER_RE.sub("", text[e:e + 100], count=1)[:80])
        kind = None
        for rx in right_res:
            if rx.match(after):
                kind = "asked"
                break
        if kind is None and left_folded:
            before = unit_fold(text[max(0, s - 40):s]).rstrip()
            if any(before.endswith(lf) and (len(before) == len(lf)
                                            or not before[-len(lf) - 1].isalnum())
                   for lf in left_folded if lf):
                kind = "asked"
        if kind is None and (_OTHER_SYM_RE.match(after) or _OTHER_WORD_RE.match(after)):
            kind = "other"
        if kind is None:
            if nxt[:1].isalpha() or nxt[:1] in ("\u00b0", "%", "\u00c5"):
                continue                       # 2nd, 3D: not a number on its own
            kind = "bare"
        out.append(Number(v, s, e, m.group(0), kind))
    return out


def match_number(item: dict, answer: str) -> Verdict:
    d = decimals_of(item["tolerance"])
    gold = Decimal(str(item["gold_answers"][0]).replace(",", ""))
    right, left = spellings(item)
    found = numbers_in(number_fold(answer), right, left)
    asked = [n for n in found if n.kind == "asked"]
    pool = asked or [n for n in found if n.kind == "bare"]
    if not pool:
        return Verdict(False, "number", "number.none")
    n = pool[-1]
    try:
        ok = round_half_up(n.value, d) == gold
    except ArithmeticError:                                   # DecimalException included
        ok = False
    if ok:
        return Verdict(True, "number", "number.asked" if asked else "number.bare", n.raw)
    return Verdict(False, "number", "number.value", n.raw)


# ===========================================================================
# CODE
# ===========================================================================

_QUOTES = (("\u2018", "'"), ("\u2019", "'"), ("\u201c", '"'), ("\u201d", '"'))


def code_fold(text: str) -> str:
    """Whitespace next to a punctuation mark dropped (but not next to - or +,
    which may be a sign); other runs of whitespace one space; typographic quotes
    and the minus sign as ASCII. Nothing else."""
    t = str(text).replace("\r\n", "\n").replace("\u2212", "-")
    for a, b in _QUOTES:
        t = t.replace(a, b)
    t = re.sub(r"\s*([^\w\s+\-])\s*", r"\1", t)
    return re.sub(r"\s+", " ", t).strip()


def _code_hit(g: str, a: str) -> Optional[int]:
    i = a.find(g)
    while i >= 0:
        j = i + len(g)
        before, after = a[i - 1:i], a[j:j + 2]
        ok = True
        if (g[0].isalnum() or g[0] == "_") and before and (before.isalnum() or before == "_"):
            ok = False
        if g[0].isdigit() and before in ("-", "+", "."):
            ok = False
        if g[0] in "-+" and before and before.isalnum():
            ok = False
        if (g[-1].isalnum() or g[-1] == "_") and after[:1] and (after[:1].isalnum() or after[:1] == "_"):
            ok = False
        if g[-1].isdigit() and len(after) == 2 and after[0] in ".," and after[1].isdigit():
            ok = False
        if ok:
            return i
        i = a.find(g, i + 1)
    return None


def match_code(golds: Sequence[str], answer: str) -> Verdict:
    a = code_fold(answer)
    for gold in golds:
        g = code_fold(gold)
        if g and _code_hit(g, a) is not None:
            return Verdict(True, "code", "code.match", gold)
    return Verdict(False, "code", "code.none")


# ===========================================================================
# The entry point
# ===========================================================================

def rule_of(item: dict) -> str:
    at = item.get("answer_type")
    if at not in RULE_OF_TYPE:
        raise ValueError(f"{item.get('qid')!r}: answer_type {at!r} is not one of "
                         f"{sorted(RULE_OF_TYPE)}")
    return RULE_OF_TYPE[at]


def match(item: dict, answer: str) -> Verdict:
    """Is `answer` a correct answer to TechQA `item`? See the module docstring."""
    rule = rule_of(item)
    text = clean(answer)
    if not text:
        return Verdict(False, rule, "empty")
    if rule == "term":
        return match_term(item["gold_answers"], text)
    if rule == "number":
        return match_number(item, text)
    return match_code(item["gold_answers"], text)


def is_correct(item: dict, answer: str) -> bool:
    return match(item, answer).correct
