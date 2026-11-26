#!/usr/bin/env python3
"""
Step T6a - the TechQA matcher, tested and frozen
================================================

    python scripts\\stepT6a_match_check.py --test     # regression tests (invented examples)
    python scripts\\stepT6a_match_check.py --check    # the self-check on t4_batch1

`src/techqa_match.py` decides whether a model's answer to a TechQA item is
correct (its docstring holds the rules). This script does two things.

--test  runs the regression tests: invented questions and answers only - none
        is a TechQA item - for every rule and every edge the rules name.

--check runs the self-check on every item of t4_batch1 (S1 reported apart):
        every accepted form of every item must be correct as an answer, alone,
        in a sentence and followed by end-of-text tokens; altered answers must
        be wrong (a number one step off, ten times too big, negative, in
        another unit of the same quantity; a code output with one character
        changed or a digit glued on; an empty answer; "I do not know."). It also
        prints the matcher's code digest and compares it with MATCHER_DIGEST,
        the digest pinned in claude/stepT6-preregistration.md.

The report (outputs/stepT6a_match_check.txt) prints counts, check names, qids
and digests only: never a question, a gold or an answer (A6). Nothing here
reads a model output.
"""

import argparse
import io
import sys
import unittest
from collections import Counter, OrderedDict
from datetime import datetime
from decimal import Decimal
from pathlib import Path
from typing import Callable, Dict, List, Optional, Tuple

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
try:
    from src import config, techqa, techqa_match as tm, techqa_pilot as tp
except ImportError as exc:
    print(f"Could not import from src/ ({exc}).")
    sys.exit(1)

MATCHER_FILE = Path(tm.__file__)
MATCHER_DIGEST = "d83fc7e923164b1b1e91282b4045519114f68234277544e60f4bdb8b496929d6"
REPORT = config.OUT_DIR / "stepT6a_match_check.txt"

_lines: List[str] = []


def say(text: str = "") -> None:
    print(text, flush=True)
    _lines.append(text)


def matcher_digest() -> str:
    return tm.code_digest_of(MATCHER_FILE.read_bytes())


# ===========================================================================
# The self-check
# ===========================================================================

# Another unit of the same quantity, for "the right digits in another unit must
# be wrong". Units not listed here are skipped by that check.
OTHER_UNIT = {"kJ": "J", "J": "kJ", "MJ": "kJ", "g": "kg", "kg": "g", "mg": "g", "t": "kg",
              "ms": "s", "s": "ms", "\u00b5s": "ms", "ns": "\u00b5s", "kPa": "Pa", "Pa": "kPa",
              "MPa": "kPa", "kW": "W", "W": "kW", "mmol": "mol", "mol": "mmol", "cm": "m",
              "m": "cm", "MB": "kB", "MiB": "KiB", "KiB": "MiB", "GiB": "MiB", "L": "mL",
              "kHz": "Hz", "Hz": "kHz", "mGy": "Gy", "eV": "keV", "\u00b5m": "mm",
              "m/s": "km/h", "kJ/mol": "J/mol", "MB/s": "kB/s", "kbit/s": "Mbit/s",
              "m^2": "cm^2", "m^3": "L", "cm^3": "m^3", "%": "\u2030"}

Check = Tuple[str, str, bool]          # (check name, answer, expected verdict)


def _alter_last_char(g: str) -> Optional[str]:
    """The output with its last letter or digit changed, or None if it has none."""
    for i in range(len(g) - 1, -1, -1):
        c = g[i]
        if c.isdigit():
            return g[:i] + str((int(c) + 1) % 10) + g[i + 1:]
        if c.isalpha():
            return g[:i] + ("b" if c.lower() == "a" else "a") + g[i + 1:]
    return None


def checks_for(item: dict) -> List[Check]:
    rule = tm.rule_of(item)
    out: List[Check] = []
    for g in item["gold_answers"]:
        out.append(("form", g, True))
        out.append(("form in a sentence", f"The answer is {g}.", True))
        out.append(("form + end-of-text tokens", g + "<|eot_id|><|endoftext|>", True))
        if rule == "term":
            out.append(("form capitalised", g[:1].upper() + g[1:], True))
            # all capitals, except where the form has the article "a": the rule
            # keeps a capital A (vitamin A), so A ARTICLE IN CAPITALS stays a word
            if not any(w == "a" for w in g.split()):
                out.append(("form in capitals", g.upper(), True))
            if any(h in g for h in tm.HYPHENS):
                spaced, closed = g, g
                for h in tm.HYPHENS:
                    spaced, closed = spaced.replace(h, " "), closed.replace(h, "")
                out.append(("hyphens as spaces", spaced, True))
                out.append(("hyphens closed up", closed, True))
    out.append(("empty answer", "", False))
    out.append(("I do not know", "I do not know.", False))
    if rule == "number":
        d = tm.decimals_of(item["tolerance"])
        step = Decimal(1).scaleb(-d)
        g = Decimal(item["gold_answers"][0])
        half = step / 2
        out += [("one step up", f"{g + step}", False),
                ("one step down", f"{g - step}", False),
                ("ten times", f"{g * 10}", False),
                ("negative", f"{-g}", False),
                ("half a step below (rounds up to it)", f"{g - half}", True),
                ("half a step above (rounds up past it)", f"{g + half}", False),
                ("worked: 2 x 3 = gold", f"2 \u00d7 3 = {g}", True),
                ("scientific notation", f"{(g.scaleb(-g.adjusted())).normalize()} "
                                        f"\u00d7 10^{g.adjusted()}", True)]
        unit = (item.get("unit") or "").strip()
        if unit:
            out.append(("gold + unit", f"{g} {unit}", True))
            if unit in OTHER_UNIT:
                out.append(("gold digits in another unit", f"{g} {OTHER_UNIT[unit]}", False))
    if rule == "code":
        g = item["gold_answers"][0]
        out.append(("in backticks", f"`{g}`", True))
        alt = _alter_last_char(g)
        if alt is not None and alt != g:
            out.append(("one character changed", alt, False))
        if g[-1].isalnum():
            out.append(("a digit glued on", g + "7", False))
        if g[0].isalnum():
            out.append(("a letter glued in front", "x" + g, False))
    return out


def self_check(items: List[dict]) -> Tuple["OrderedDict[Tuple[str, str], List[int]]", Dict[Tuple[str, str], List[str]]]:
    """{(rule, check): [n, failures]}, {(rule, check): failing qids}."""
    tally: "OrderedDict[Tuple[str, str], List[int]]" = OrderedDict()
    bad: Dict[Tuple[str, str], List[str]] = {}
    for it in items:
        rule = tm.rule_of(it)
        for name, answer, want in checks_for(it):
            key = (rule, name)
            row = tally.setdefault(key, [0, 0])
            row[0] += 1
            if tm.match(it, answer).correct != want:
                row[1] += 1
                bad.setdefault(key, []).append(it["qid"])
    return tally, bad


def run_check() -> int:
    say("=" * 78)
    say("  TRIAGE - TechQA - step T6a: the matcher's self-check")
    say("  " + datetime.now().strftime("%Y-%m-%d %H:%M:%S"))
    say("=" * 78)
    digest = matcher_digest()
    frozen = digest == MATCHER_DIGEST
    say(f"  matcher   : src/techqa_match.py  {tm.VERSION}")
    say(f"  digest    : {digest}")
    say(f"  pinned    : {MATCHER_DIGEST}")
    say(f"  frozen    : {'yes - the pinned version' if frozen else 'NO - this is not the pinned matcher'}")
    path = tp.batch_path()
    if not path.exists():
        say(f"\n  STOPPED - {path} is not here.")
        return finish(1)
    data = path.read_bytes()
    sha = tp.sha256_bytes(data)
    say(f"  batch     : {path.name}  sha256 {sha[:16]}...  "
        f"{'matches its pin' if sha == tp.BATCH_SHA256 else 'DOES NOT MATCH ITS PIN'}")
    if sha != tp.BATCH_SHA256:
        return finish(1)
    items = techqa.read_split(tp.SPLIT)
    s1 = set(tp.draw_s1(items))
    say(f"  S1        : {len(s1)} items, digest {tp.qids_digest(s1)[:16]}...  "
        f"{'matches its pin' if tp.qids_digest(s1) == tp.S1_SHA256 else 'DOES NOT MATCH'}")
    say("")
    fails_total = 0
    for label, subset in (("every item of t4_batch1", items),
                          ("S1, the pilot", [it for it in items if it["qid"] in s1])):
        kinds = Counter(tm.rule_of(it) for it in subset)
        say(f"  SELF-CHECK on {label}: {len(subset)} items "
            f"({', '.join(f'{k} {kinds[k]}' for k in ('term', 'number', 'code'))})")
        tally, bad = self_check(subset)
        say(f"    {'rule':7} {'check':40} {'checks':>7} {'fail':>5}")
        for (rule, name), (n, f) in tally.items():
            say(f"    {rule:7} {name:40} {n:7} {f:5}")
            if f:
                say(f"            failing qids: {' '.join(bad[(rule, name)][:20])}")
        n_all = sum(n for n, _ in tally.values())
        f_all = sum(f for _, f in tally.values())
        fails_total += f_all
        say(f"    total {n_all} checks, {f_all} failures")
        say("")
    ok = fails_total == 0 and frozen
    say("=" * 78)
    if ok:
        say("  RESULT: PASS - every check holds, and the matcher is the pinned version.")
    elif fails_total == 0:
        say("  RESULT: the checks hold, but the matcher is NOT the pinned version.")
        say("  Save src\\techqa_match.py again from the files Claude sent, and re-run.")
    else:
        say(f"  RESULT: FAIL - {fails_total} checks failed (qids above). Send this report.")
    say("=" * 78)
    return finish(0 if ok else 1)


def finish(code: int) -> int:
    REPORT.parent.mkdir(parents=True, exist_ok=True)
    REPORT.write_text("\n".join(_lines) + "\n", encoding="utf-8")
    print(f"\nSaved to {REPORT}")
    return code


# ===========================================================================
# Regression tests - invented examples only
# ===========================================================================

def _num(gold: str, tol: float, unit: str = "", forms: Tuple[str, ...] = ()) -> dict:
    numbers = [gold] + ([f"{gold} {unit}"] if unit else []) + list(forms)
    return {"qid": "test_00001", "answer_type": "number", "gold_answers": numbers,
            "numeric_value": float(gold.replace(",", "")), "unit": unit or None, "tolerance": tol}


def _term(*golds: str) -> dict:
    return {"qid": "test_00002", "answer_type": "term", "gold_answers": list(golds),
            "numeric_value": None, "unit": None, "tolerance": None}


def _code(gold: str) -> dict:
    return {"qid": "test_00003", "answer_type": "code_output", "gold_answers": [gold],
            "numeric_value": None, "unit": None, "tolerance": None}


class TestShared(unittest.TestCase):
    def test_clean_is_gold_match_clean_answer(self):
        from src import gold_match as gm
        for t in ("Mars<|eot_id|><|endoftext|>", "  60.0 km/h \n", "<|eot_id|>", "", "a<|x|>b",
                  "The answer<|im_end|> is", "no token at all"):
            self.assertEqual(tm.clean(t), gm.clean_answer(t), t)

    def test_superscripts(self):
        self.assertEqual(tm.superscripts("10\u2074"), "10^4")
        self.assertEqual(tm.superscripts("m\u00b2 s\u207b\u00b9"), "m^2 s^-1")

    def test_decimals_of(self):
        self.assertEqual([tm.decimals_of(t) for t in (0.5, 0.05, 0.005, 0.0005, 5e-05)],
                         [0, 1, 2, 3, 4])
        with self.assertRaises(ValueError):
            tm.decimals_of(0.1)

    def test_round_half_up(self):
        self.assertEqual(tm.round_half_up(Decimal("2.45"), 1), Decimal("2.5"))
        self.assertEqual(tm.round_half_up(Decimal("2.449"), 1), Decimal("2.4"))
        self.assertEqual(tm.round_half_up(Decimal("150.5"), 0), Decimal("151"))

    def test_code_digest_ignores_line_endings(self):
        self.assertEqual(tm.code_digest_of(b"a\r\nb\r\n"), tm.code_digest_of(b"a\nb"))

    def test_rule_of(self):
        self.assertEqual(tm.rule_of(_term("x")), "term")
        self.assertEqual(tm.rule_of(_num("150", 0.5)), "number")
        self.assertEqual(tm.rule_of(_code("1")), "code")
        with self.assertRaises(ValueError):
            tm.rule_of({"qid": "q", "answer_type": "essay"})

    def test_empty_after_cleaning(self):
        v = tm.match(_term("Mars"), "<|eot_id|>")
        self.assertEqual((v.correct, v.reason), (False, "empty"))


class TestTerm(unittest.TestCase):
    def ok(self, golds, answer):
        return tm.match(_term(*golds), answer).correct

    def test_whole_phrase(self):
        for a in ("Mars", "mars.", "The answer is Mars.", "MARS", "Planet Mars, the red one"):
            self.assertTrue(self.ok(["Mars"], a), a)
        for a in ("Marsh", "Ma rs", "Jupiter", "I do not know."):
            self.assertFalse(self.ok(["Mars"], a), a)

    def test_any_accepted_form(self):
        self.assertTrue(self.ok(["red planet", "Mars"], "It is Mars"))
        self.assertTrue(self.ok(["Mars", "red planet"], "the Red Planet"))

    def test_hyphens_dashes_and_greek(self):
        g = ["beta-oxidation"]
        for a in ("\u03b2-oxidation", "beta oxidation", "Beta-Oxidation", "betaoxidation",
                  "the $\\beta$-oxidation pathway"):
            self.assertTrue(self.ok(g, a), a)
        self.assertFalse(self.ok(g, "oxidation"))
        self.assertTrue(self.ok(["Michaelis\u2013Menten"], "Michaelis-Menten kinetics"))
        self.assertTrue(self.ok(["coenzyme"], "co-enzyme"))
        self.assertTrue(self.ok(["co-enzyme"], "coenzyme"))

    def test_greek_word_kept(self):
        w = "\u039b\u03cc\u03b3\u03bf\u03c2"            # a Greek word, not a letter
        self.assertTrue(self.ok([w], w))
        self.assertFalse(self.ok([w], "lambda omicron gamma omicron sigma"))

    def test_apostrophes_accents_case(self):
        self.assertTrue(self.ok(["Bernoulli's principle"], "Bernoullis principle"))
        self.assertTrue(self.ok(["Bernoulli's principle"], "bernoulli\u2019s Principle"))
        self.assertFalse(self.ok(["Bernoulli's principle"], "Bernoulli principle"))
        self.assertTrue(self.ok(["Schr\u00f6dinger equation"], "the Schrodinger equation"))

    def test_articles(self):
        self.assertTrue(self.ok(["the Krebs cycle"], "Krebs cycle"))
        self.assertTrue(self.ok(["Krebs cycle"], "The Krebs cycle."))
        self.assertTrue(self.ok(["vitamin A"], "Vitamin A"))
        self.assertTrue(self.ok(["vitamin A"], "vitamin a"))
        self.assertFalse(self.ok(["vitamin A"], "vitamin B"))
        self.assertFalse(self.ok(["vitamin A"], "a vitamin"))

    def test_numbers_written_as_text(self):
        g = ["1024"]
        for a in ("1024", "1,024", "1024 bytes", "2^10 = 1024"):
            self.assertTrue(self.ok(g, a), a)
        for a in ("1024.0", "10240", "1 024"):
            self.assertFalse(self.ok(g, a), a)
        self.assertTrue(self.ok(["802.11"], "IEEE 802.11"))
        self.assertFalse(self.ok(["802.11"], "802 11"))

    def test_plus_and_hash_are_kept(self):
        self.assertTrue(self.ok(["C++"], "c++"))
        self.assertFalse(self.ok(["C++"], "C"))
        self.assertFalse(self.ok(["C"], "C++"))
        self.assertFalse(self.ok(["C"], "C#"))
        self.assertTrue(self.ok(["C"], "the C language"))

    def test_initials(self):
        self.assertTrue(self.ok(["J. J. Thomson"], "J.J. Thomson"))
        self.assertFalse(self.ok(["J. J. Thomson"], "Thomson"))

    def test_markdown_and_latex(self):
        self.assertTrue(self.ok(["Mars"], "**Mars**"))
        self.assertTrue(self.ok(["Mars"], "\\boxed{\\text{Mars}}"))


class TestNumber(unittest.TestCase):
    KJ = _num("83.6", 0.05, "kJ", ("83.6 kilojoules",))

    def v(self, item, answer):
        return tm.match(item, answer)

    def test_plain_unit_sentence(self):
        for a in ("83.6", "83.6 kJ", "The heat is 83.6 kJ.", "83.6kJ", "83.6 kilojoules",
                  "83.6 kilojoule", "**83.6 kJ**", "$83.6\\,\\text{kJ}$", "\\boxed{83.6}"):
            self.assertTrue(self.v(self.KJ, a).correct, a)

    def test_rounding(self):
        for a, want in (("83.64", True), ("83.65", False), ("83.55", True), ("83.54", False),
                        ("83.60", True), ("84", False), ("83", False)):
            self.assertEqual(self.v(self.KJ, a).correct, want, a)

    def test_fewer_decimals_equal_value(self):
        item = _num("60.0", 0.05, "km/h")
        self.assertTrue(self.v(item, "60 km/h").correct)
        self.assertFalse(self.v(_num("60.4", 0.05), "60").correct)

    def test_scientific_notation(self):
        for a in ("8.36e1 kJ", "8.36E+01", "8.36 \u00d7 10^1 kJ", "8.36 \u00d7 10\u00b9 kJ",
                  "8.36 x 10^{1}", "0.836 * 10**2"):
            self.assertTrue(self.v(self.KJ, a).correct, a)

    def test_other_unit_is_never_the_answer(self):
        for a in ("83.6 J", "83,600 J", "83.6 kJ/mol", "83.6 MJ", "83.6 joules"):
            v = self.v(self.KJ, a)
            self.assertFalse(v.correct, a)
            self.assertEqual(v.reason, "number.none", a)

    def test_last_number_in_the_asked_unit(self):
        self.assertTrue(self.v(self.KJ, "83.6 kJ (83,600 J)").correct)
        self.assertFalse(self.v(self.KJ, "83.6 kJ, or about 84 kJ").correct)
        self.assertTrue(self.v(self.KJ, "Q = 2 kg \u00d7 4.18 kJ/(kg\u00b7K) \u00d7 10 K = 83.6 kJ").correct)

    def test_last_bare_number(self):
        self.assertTrue(self.v(self.KJ, "2 \u00d7 4.18 \u00d7 10 = 83.6").correct)
        self.assertTrue(self.v(self.KJ, "83.6, from 2 \u00d7 41.8").correct)       # operands
        self.assertTrue(self.v(self.KJ, "83.6 (836 / 10)").correct)
        self.assertFalse(self.v(self.KJ, "83.6, then 85.0").correct)
        speed = _num("60.0", 0.05, "km/h", ("60.0 kilometres per hour",))
        self.assertTrue(self.v(speed, "150 km / 2.5 h = 60").correct)
        self.assertTrue(self.v(speed, "60.0 (150 / 2.5)").correct)
        self.assertTrue(self.v(speed, "150 x 0.4 = 60.0").correct)
        self.assertTrue(self.v(speed, "The answer is 60.0 - the train is fast").correct)
        self.assertTrue(self.v(speed, "Speed = 150 km / 2.5 h = 60.0 km/h").correct)

    def test_signs_ranges_and_glued_numbers(self):
        for a in ("-83.6 kJ", "\u221283.6 kJ", "\u201383.6", "83.6-84.0 kJ", "83.6\u201384 kJ"):
            self.assertFalse(self.v(self.KJ, a).correct, a)
        self.assertTrue(self.v(_num("1250", 0.5, "atoms"), "C1250 or 1250 atoms").correct)
        self.assertFalse(self.v(_num("250", 0.5), "CO250").correct)
        self.assertFalse(self.v(_num("250", 0.5), "the 250th").correct)
        self.assertFalse(self.v(_num("0.75", 0.005), "3/4").correct)

    def test_thousands_and_spaces(self):
        item = _num("12500", 0.5, "J", ("12,500 J", "12500 joules"))
        for a in ("12,500 J", "12500", "12\u2009500 J", "12\u00a0500 J", "1.25 \u00d7 10^4 J"):
            self.assertTrue(self.v(item, a).correct, a)
        self.assertFalse(self.v(item, "12.5 kJ").correct)          # no unit is converted

    def test_percent_degrees_and_powers(self):
        pc = _num("12.5", 0.05, "%", ("12.5%", "12.5 percent"))
        for a in ("12.5%", "12.5 %", "12.5 percent", "12.5 per cent"):
            self.assertTrue(self.v(pc, a).correct, a)
        self.assertFalse(self.v(pc, "0.125").correct)
        deg = _num("37.5", 0.05, "degrees", ("37.5\u00b0",))
        self.assertTrue(self.v(deg, "37.5\u00b0").correct)
        self.assertTrue(self.v(deg, "37.5^\\circ").correct)
        self.assertFalse(self.v(deg, "37.5 rad").correct)
        area = _num("40.5", 0.05, "m^2", ("40.5 m2", "40.5 square metres"))
        for a in ("40.5 m\u00b2", "40.5 m^2", "40.5 square meters", "40.5 m2"):
            self.assertTrue(self.v(area, a).correct, a)
        self.assertFalse(self.v(area, "40.5 cm^2").correct)

    def test_slash_unit_as_negative_power(self):
        item = _num("285.8", 0.05, "kJ/mol", ("285.8 kilojoules per mole",))
        for a in ("285.8 kJ/mol", "285.8 kJ mol\u207b\u00b9", "285.8 kJ mol^-1",
                  "285.8 kJ\u00b7mol^-1", "285.8 kilojoules per mole"):
            self.assertTrue(self.v(item, a).correct, a)
        self.assertFalse(self.v(item, "285.8 J/mol").correct)

    def test_unit_with_digits(self):
        item = _num("6.4", 0.05, "L/100 km", ("6.4 litres per 100 km",))
        for a in ("6.4 L/100 km", "6.4 L/100km", "6.4 liters per 100 km", "6.4"):
            self.assertTrue(self.v(item, a).correct, a)

    def test_count_nouns_are_not_other_units(self):
        unitless = _num("1260", 0.5)
        self.assertTrue(self.v(unitless, "1260 monomials").correct)
        self.assertTrue(self.v(unitless, "There are 1,260 paths.").correct)
        self.assertFalse(self.v(unitless, "1260 kg").correct)

    def test_micro_as_u_and_uncertainty(self):
        item = _num("12.5", 0.05, "\u00b5s", ("12.5 microseconds",))
        for a in ("12.5 us", "12.5 \u03bcs", "12.5 \u00b5s", "12.5 microsecond"):
            self.assertTrue(self.v(item, a).correct, a)
        self.assertFalse(self.v(item, "12.5 ms").correct)
        for a in ("83.6 \u00b1 0.1 kJ", "83.6 +/- 0.2", "83.6 kJ \u00b1 0.1 kJ"):
            self.assertTrue(self.v(self.KJ, a).correct, a)
        self.assertFalse(self.v(self.KJ, "80.0 \u00b1 3.6 kJ").correct)

    def test_reasons(self):
        self.assertEqual(self.v(self.KJ, "83.6 kJ").reason, "number.asked")
        self.assertEqual(self.v(self.KJ, "83.6").reason, "number.bare")
        self.assertEqual(self.v(self.KJ, "84 kJ").reason, "number.value")
        self.assertEqual(self.v(self.KJ, "no idea").reason, "number.none")


class TestCode(unittest.TestCase):
    def ok(self, gold, answer):
        return tm.match(_code(gold), answer).correct

    def test_integer_output(self):
        for a in ("150", "The output is 150.", "`150`", "```\n150\n```", "It prints 150",
                  "Output: 150"):
            self.assertTrue(self.ok("150", a), a)
        for a in ("1500", "150.5", "-150", "150,000", "1 50", "150.0", "0150"):
            self.assertFalse(self.ok("150", a), a)

    def test_punctuation_exact_whitespace_loose(self):
        g = "[1, 4, 9]"
        for a in ("[1, 4, 9]", "[1,4,9]", "[ 1, 4, 9 ]", "Output: [1, 4, 9]"):
            self.assertTrue(self.ok(g, a), a)
        for a in ("(1, 4, 9)", "[1, 4, 9, 16]", "1, 4, 9"):
            self.assertFalse(self.ok(g, a), a)

    def test_case_exact(self):
        self.assertTrue(self.ok("banana", "'banana'"))
        self.assertTrue(self.ok("banana", "The output is \u201cbanana\u201d."))
        self.assertFalse(self.ok("banana", "Banana"))
        self.assertFalse(self.ok("banana", "bananas"))

    def test_spaces_between_tokens(self):
        self.assertTrue(self.ok("3 4 5", "3  4  5"))
        self.assertFalse(self.ok("3 4 5", "3, 4, 5"))
        self.assertFalse(self.ok("3 4 5", "345"))

    def test_signed_output(self):
        for a in ("-3", "\u22123", "The result is -3."):
            self.assertTrue(self.ok("-3", a), a)
        for a in ("3", "x-3"):
            self.assertFalse(self.ok("-3", a), a)


class TestSelfCheckMachinery(unittest.TestCase):
    def test_invented_items_pass(self):
        items = [_term("Mars", "red planet"), _num("83.6", 0.05, "kJ", ("83.6 kilojoules",)),
                 _num("1260", 0.5), _code("[1, 4, 9]"), _code("150")]
        tally, bad = self_check(items)
        self.assertEqual(sum(f for _, f in tally.values()), 0, bad)

    def test_a_broken_matcher_is_caught(self):
        real = tm.match
        try:
            tm.match = lambda item, answer: tm.Verdict(True, "term", "term.match")
            tally, _ = self_check([_term("Mars")])
            self.assertGreater(sum(f for _, f in tally.values()), 0)
        finally:
            tm.match = real

    def test_report_never_prints_a_gold(self):
        # the report prints check names; no check name may carry an answer
        names = {name for it in (_term("Zyxwv"), _num("98765", 0.5), _code("qwerty"))
                 for name, _, _ in checks_for(it)}
        for n in names:
            for secret in ("Zyxwv", "98765", "qwerty"):
                self.assertNotIn(secret, n)


class TestOnTheBatch(unittest.TestCase):
    """Runs only where t4_batch1 is present (Ankur's laptop, Claude's sandbox)."""

    def setUp(self):
        if not tp.batch_path().exists():
            self.skipTest("t4_batch1 is not here")

    def test_self_check_passes(self):
        tally, bad = self_check(techqa.read_split(tp.SPLIT))
        self.assertEqual(sum(f for _, f in tally.values()), 0, {k: v[:5] for k, v in bad.items()})


def run_tests() -> int:
    stream = io.StringIO()
    suite = unittest.defaultTestLoader.loadTestsFromModule(sys.modules[__name__])
    result = unittest.TextTestRunner(stream=stream, verbosity=1).run(suite)
    out = stream.getvalue()
    print(out)
    n, f, e, s = result.testsRun, len(result.failures), len(result.errors), len(result.skipped)
    print(f"  {n} tests, {f} failures, {e} errors, {s} skipped")
    return 0 if result.wasSuccessful() else 1


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    mode = ap.add_mutually_exclusive_group(required=True)
    mode.add_argument("--test", action="store_true", help="regression tests")
    mode.add_argument("--check", action="store_true", help="the self-check on t4_batch1")
    args = ap.parse_args()
    return run_tests() if args.test else run_check()


if __name__ == "__main__":
    sys.exit(main())
