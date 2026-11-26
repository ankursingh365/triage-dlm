#!/usr/bin/env python3
"""
Phase T, step T1 - the TechQA style pilot (70 items) and the loader LOCK
=======================================================================

    python scripts\\stepT1_style_pilot.py --test            # regression tests only
    python scripts\\stepT1_style_pilot.py --verify-online   # pin Wikipedia revisions, then build
    python scripts\\stepT1_style_pilot.py                   # build + LOCK report (offline)

Runs on the laptop; no GPU. `--verify-online` needs internet access to
en.wikipedia.org: 40 requests, paced for Wikimedia's rate limits (one every
7 s, about 5 minutes; one per second with `--contact`). Progress is saved
after every article, so an interrupted or rate-limited run resumes where it
stopped when the same command is run again.

WHAT THIS STEP IS FOR
=====================
Ten example items per domain, of all three kinds, for Ankur to approve the
style, the difficulty and the answer length before anything is built at
scale - and proof that TechQA plugs into the real pipeline exactly like
TriviaQA: loaded by `src/data.py`, prompted by `build_prompt_text`, guarded by
`assert_evidence_withheld`, passed through `data_quality.clean_records`, and
testable by `src/gold_match.py` rule M3.

    domain        grounded  computed  executed
    physics           5         5         -
    chemistry         5         5         -
    biology          10         -         -       (D4: biology is 100% grounded)
    engineering       5         5         -
    cs                5         5         -
    programming       5         -         5
    maths             5         5         -
                     40        25         5   = 70

INPUTS
======
    data\\techqa\\pilot\\t1_specs.jsonl          70 specs, written by Claude on 2026-09-30
    data\\techqa\\pilot\\t1_wiki_revisions.json  written by --verify-online (optional)

A grounded spec holds the question, its gold aliases and the passage it was
written from. That passage was read from Wikipedia through a cache on
2026-09-30, so it is a LOCATOR, not yet evidence: `--verify-online` fetches
the live article through the MediaWiki API, finds the passage in it, and
records the revision id and the article's own text. Only then is an item's
provenance pinned. A computed spec holds (template_id, seed); an executed
spec holds the code. Neither holds a gold answer - those are computed and
executed here.

OUTPUTS
=======
    data\\techqa\\pilot\\t1_style_pilot.jsonl    the split "t1_pilot" (src/techqa.py)
    data\\techqa\\pilot\\t1_style_pilot.sha256   manifest: sha256 of inputs and output
    data\\techqa\\pilot\\t1_review.md            the review sheet for Ankur
    outputs\\stepT1_style_pilot.txt             the LOCK report

THE LOCKS
=========
    L1  per-item rules    70 / 70 pass `techqa.check_item` (schema, answer,
                          question, leakage, distinctiveness, and the kind's
                          own rule: answer in passage / regeneration / execution)
    L2  split rules       10 per domain, the kind mix above, unique qids, no
                          near-duplicate questions
    L3  loader            `data.load_records("techqa_<domain>", split="t1_pilot")`
                          returns the 10 items of every domain, in file order
    L4  prompt + guard    `build_prompt_text` and `assert_evidence_withheld`
                          accept every record
    L5  data_quality      `clean_records` keeps all 70 (it must never drop
                          TechQA items: that would unbalance the domains)
    L6  provenance        every grounded item carries a pinned Wikipedia
                          revision; PENDING until --verify-online has run
    L7  reproducible      without the sidecar, this build is byte-identical to
                          Claude's sandbox build (sha256 below). It pins THIS
                          delivery: any change to the specs or the templates
                          changes the hash, and the new expected value is set
                          in the same change and recorded in the plan. With a
                          sidecar, a rebuild from the same specs and sidecar
                          must reproduce the previous build's sha256 (read
                          from the manifest)

`--test` additionally LOCKs `src/data.py`: the code of every function
TriviaQA, HotpotQA and CommonsenseQA use is identical to the Phase C version,
docstrings and the lines tagged `# [TechQA]` aside (fingerprints below), and,
where `data/raw` caches exist, loading them yields exactly the cached records.

RUN LOG
=======
    2026-09-30  run 1 on Ankur's laptop: --test 38/38 (cache round-trip
                included); offline build byte-identical to the sandbox build
                (L7 PASS on Windows, CPython 3.13.7); --verify-online stopped
                at article 14/40 with HTTP 429 Too Many Requests. Cause: a
                User-Agent without contact information puts the client in
                Wikimedia's lowest rate-limit class (about 10 requests per
                minute) and the script sent one per second, with no
                Retry-After handling and no saved progress. Fixed in v0.2:
                paced requests, Retry-After, resume, and tests for all three.
    2026-09-30  run 2 (v0.2): --test 53/53; no HTTP 429 at the 7 s pace; 39
                of 40 grounded items pinned (31 verbatim, 8 located, all
                score 1.000). bio_00007 (Ribosome) FAILED, best score 0.127:
                its locator, read from a cached copy of the article, matches
                that copy but not the live revision 1374738454, whose wording
                differs from it. Fixed in v0.3: bio_00007 is retired and replaced
                by bio_00011 (D5: a fixed item gets a new qid), whose locator
                uses two fragments chosen to survive small rewordings; a failed
                item is fetched again on every run and the report prints the
                article's live lead; a verified item takes the article's
                current title (two redirects: Mitochondrion -> Mitochondria,
                Sublimation (phase transition) -> Sublimation).
    2026-10-01  run 3 (v0.3): --test 57/57; only bio_00011 was fetched (39
                kept); it FAILED, score 0.055: the live lead of Ribosome (rev
                1374738454, unchanged since run 2) is a rewrite, not a
                rewording, so neither fragment is in it. The report printed
                that lead, as v0.3 was built to. Fixed in v0.4: bio_00011 is
                retired and replaced by bio_00012, written from the article's
                own first two sentences as printed; a section heading now ends
                a sentence (run 3 printed "... in 2009. == Overview == The
                sequence ..." as one), and the printed lead stops at the first
                heading.
    2026-10-01  run 4 (v0.4): --test 59/59; bio_00012 located (score
                1.000); all 40 grounded items pinned; L1-L7 PASS, and the
                plain rebuild reproduced the build (L7 PASS). Ankur's style
                review the same day: style approved with two fixes for answers
                that were not unique - bio_00005 ("the form of programmed cell
                death": necroptosis, pyroptosis ...) -> bio_00013, and
                math_00003 (the recurrence alone also fits the Lucas numbers)
                -> math_00011 (v0.5, D5: new qids).

DECISIONS THIS STEP RECORDS (claude/phase-t-techqa-plan.md)
===========================================================
D8  Grounded items come from Wikipedia only (CC BY-SA 4.0). OpenStax moved its
    books to CC BY-NC-SA 4.0 in March 2026 (e.g. University Physics, commit
    b375d3f, 2026-03-19), which a CC BY-SA release cannot include; and
    Wikipedia is CRADLE's retrieval corpus (step 24), so every grounded gold
    passage is also findable by the evidence arm.
D9  Computed items: one standard formula applied once, every constant given,
    at most three arithmetic operations (a named function such as C(n, k)
    counts as one), unit and rounding stated in the question.
Both accepted by Ankur at the T1 style review, 2026-10-01.
"""

from __future__ import annotations

import argparse
import ast
import dataclasses
import difflib
import email.message
import email.utils
import hashlib
import http.client
import json
import os
import re
import sys
import tempfile
import textwrap
import time
import unittest
from datetime import datetime, timezone
from decimal import Decimal
from fractions import Fraction
from pathlib import Path
from typing import Callable, Dict, List, Optional, Sequence, Tuple
from urllib.error import HTTPError, URLError
from urllib.parse import parse_qs, quote, unquote, urlencode, urlparse
from urllib.request import Request, urlopen

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))
try:
    from src import config, data, data_quality                       # noqa: E402
    from src import gold_match as gm                                  # noqa: E402
    from src import techqa                                            # noqa: E402
    from src import techqa_sandbox as sb                              # noqa: E402
    from src import techqa_templates as tt                            # noqa: E402
except ImportError as exc:                                            # pragma: no cover
    print(f"Could not import from src/ ({exc}).")
    sys.exit(1)

# Console output: Windows consoles and pipes may default to cp1252, which
# cannot print the item text (Ω, –, ...). Never fail on printing.
for _stream in (sys.stdout, sys.stderr):
    try:
        _stream.reconfigure(encoding="utf-8", errors="replace")
    except (AttributeError, ValueError):                              # pragma: no cover
        pass

# ===========================================================================
# Paths and constants
# ===========================================================================

SPLIT = "t1_pilot"
PILOT_DIR = techqa.TECHQA_DIR / "pilot"
SPECS_PATH = PILOT_DIR / "t1_specs.jsonl"
SIDECAR_PATH = PILOT_DIR / "t1_wiki_revisions.json"
OUT_JSONL = techqa.split_path(SPLIT)
MANIFEST_PATH = PILOT_DIR / "t1_style_pilot.sha256"
REVIEW_PATH = PILOT_DIR / "t1_review.md"
REPORT_PATH = config.OUT_DIR / "stepT1_style_pilot.txt"

PER_DOMAIN = 10
KIND_MIX = {
    "physics": {"grounded": 5, "computed": 5},
    "chemistry": {"grounded": 5, "computed": 5},
    "biology": {"grounded": 10},
    "engineering": {"grounded": 5, "computed": 5},
    "cs": {"grounded": 5, "computed": 5},
    "programming": {"grounded": 5, "executed": 5},
    "maths": {"grounded": 5, "computed": 5},
}

EXEC_QUESTION = "What does this Python code print?\n\n```python\n{code}\n```"
OWN_LICENSE = "CC BY-SA 4.0"          # our own computed / executed items (the release license)
GROUNDED_METHOD = "chat-draft-from-passage"   # T1: drafted by Claude from the passage

# L7: sha256 of the offline build (no sidecar) made in Claude's sandbox,
# CPython 3.11, 2026-09-30. The build is deterministic on any CPython 3.8+
# (run 1 reproduced the v0.1 value on Windows, CPython 3.13.7).
#   v0.1 / v0.2  26082e5d...  first 70 specs
#   v0.3         f4640c9a...  bio_00007 retired, bio_00011 added (run 2)
#   v0.4         9a85e92c...  bio_00011 retired, bio_00012 added (run 3)
#   v0.5         1e2edcce...  style review: bio_00005 -> bio_00013,
#                             math_00003 -> math_00011 (run 4)
EXPECTED_OFFLINE_SHA256 = "1e2edcce31f31b5c2f953c0a2898334735dfd9650534b8d41bdaf103127a775e"

# --test: source fingerprints of the functions TriviaQA / HotpotQA /
# CommonsenseQA use, computed from src/data.py as uploaded on 2026-09-30
# (docstrings and lines tagged "# [TechQA]" excluded; see fingerprint()).
DATA_PY_FINGERPRINTS = {
    "_norm_triviaqa": "2eb535c1402f5f9d762ba6a1bd68c2a0e550875ea6180f256c6401ddb61d995c",
    "_norm_hotpotqa": "97cbc3e3280f6246a6acf2d72519e369b9848826552d3f119bb5c7d279dea32e",
    "_norm_commonsenseqa": "705a1ccd03dc5066bd5f930436dc4f09b6e560dfa356abc0855f52d30435e320",
    "SPECS": "a5f2f3baa6446ca6a6e83fa3ca879d903596c24ed8c394e8e309ba696c6cc017",
    "_dedupe": "51022cdc94be46840e178a340f4ef8ac0fe59a08c62734488f57d54706f34421",
    "_hash_id": "56b5de9da1c79311e2a617d3a704fd2c9209396bbb51b220348f2f8d2cbfcf18",
    "load_records": "4f752441e6f09f4a477715d31bdd5fac0f6251f9a43c8e72b1fa003d04acb72d",
    "build_prompt_text": "0e3c3d974b7264b4c72566af6fe38981be061e656f993dea3ed86d12fc78f4fe",
    "build_prompt_ids": "cdde238019dcbdc0ec337c651756d5f1c0ec016addb11340c98d332908228138",
    "has_chat_template": "81872eccd7ed8d99c0140408fc1782e2b045b2728dab671d666a41efb6699b79",
    "assert_evidence_withheld": "4559f3fc4640b683d628d5e965a5827989bed8cfccb2740527361612082c945b",
}
QARECORD_FIELDS = ["dataset", "qid", "question", "gold_answers", "choices",
                   "evidence_titles", "evidence_passages", "split"]

_lines: List[str] = []


def say(text: str = "") -> None:
    print(text, flush=True)
    _lines.append(text)


# ===========================================================================
# Building items from specs
# ===========================================================================

def read_specs(path: Path = SPECS_PATH) -> List[dict]:
    if not path.exists():
        raise SystemExit(f"STOPPED - the specs file is missing: {path}")
    return techqa.read_jsonl(path)


def read_sidecar(path: Path = SIDECAR_PATH) -> Dict[str, dict]:
    if not path.exists():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))


def _empty_item(spec: dict) -> dict:
    return {"qid": spec["qid"], "domain": spec["domain"],
            "subdomain": spec.get("subdomain"), "question": None,
            "gold_answers": [], "answer_type": None, "numeric_value": None,
            "unit": None, "tolerance": None, "source": {}, "generator": {},
            "checks": {}, "verified_by_human": None}


def build_grounded(spec: dict, verified: Optional[dict]) -> dict:
    """A grounded item. With a verified sidecar entry, the passage becomes the
    article's own text at the pinned revision, and the title and URL become
    the article's current ones (redirects resolved: "Mitochondrion" is now
    "Mitochondria"), so they match the Wikipedia corpus of step 24. Otherwise
    the passage stays the locator read on 2026-09-30 and the revision stays
    null (L6 PENDING)."""
    item = _empty_item(spec)
    src = spec["source"]
    title, url = src["title"], src["url"]
    passage, revision, accessed = src["passage"], None, src["accessed"]
    if verified and verified.get("status") in VERIFIED_STATUSES:
        passage = verified["passage"]
        revision = verified["revision"]
        accessed = verified["retrieved"]
        if verified.get("title"):
            title, url = verified["title"], canonical_url(verified["title"])
    item.update(question=spec["question"], gold_answers=list(spec["gold_answers"]),
                answer_type="term")
    item["source"] = {"kind": "grounded", "title": title, "url": url,
                      "license": src["license"], "passage": passage,
                      "revision": revision, "accessed": accessed}
    item["generator"] = {"method": GROUNDED_METHOD, "template_id": None,
                         "seed": None, "params": None}
    return item


def build_computed(spec: dict) -> dict:
    """A computed item: `instantiate` draws the parameters and solves them twice."""
    item = _empty_item(spec)
    t = tt.REGISTRY[spec["template_id"]]
    f = tt.instantiate(spec["template_id"], spec["seed"])
    item.update(subdomain=t.subdomain, question=f["question"],
                gold_answers=f["gold_answers"], answer_type="number",
                numeric_value=f["numeric_value"], unit=f["unit"],
                tolerance=f["tolerance"])
    item["source"] = {"kind": "computed", "title": f"TechQA template {t.template_id}",
                      "url": None, "license": OWN_LICENSE, "passage": None,
                      "revision": None, "accessed": None}
    item["generator"] = {"method": "template", "template_id": t.template_id,
                         "seed": spec["seed"], "params": f["params"]}
    item["checks"] = {"formula": t.formula, "rejected_draws": f["draws"] - 1}
    return item


def build_executed(spec: dict) -> dict:
    """An executed item: the gold answer is what the snippet prints."""
    item = _empty_item(spec)
    code = spec["code"]
    result = sb.execute(code)
    item.update(question=EXEC_QUESTION.format(code=code),
                gold_answers=[result.output] if result.ok else [],
                answer_type="code_output")
    item["source"] = {"kind": "executed", "title": "TechQA snippet", "url": None,
                      "license": OWN_LICENSE, "passage": None, "revision": None,
                      "accessed": None}
    item["generator"] = {"method": "python-exec", "template_id": None, "seed": None,
                         "params": {"hash_seeds": list(sb.HASH_SEEDS)}}
    if not result.ok:
        item["checks"] = {"execution_error": result.detail}
    return item


def build_items(specs: Sequence[dict], sidecar: Dict[str, dict]) -> List[dict]:
    items = []
    for spec in specs:
        kind = spec["kind"]
        if kind == "grounded":
            items.append(build_grounded(spec, sidecar.get(spec["qid"])))
        elif kind == "computed":
            items.append(build_computed(spec))
        elif kind == "executed":
            items.append(build_executed(spec))
        else:
            raise ValueError(f"{spec.get('qid')}: unknown kind {kind!r}")
    return items


def attach_item_checks(items: List[dict]) -> Dict[str, List[Tuple[str, str]]]:
    """L1 for every item; the verdict is stored in the item's `checks`."""
    problems = {}
    for it in items:
        found = techqa.check_item(it)
        problems[it["qid"]] = found
        it["checks"] = dict(it.get("checks") or {})
        it["checks"]["t1_rules"] = "pass" if not found else sorted({c for c, _ in found})
    return problems


# ===========================================================================
# --verify-online: pin the Wikipedia revision of every grounded passage
# ===========================================================================

#
# Politeness, and why it is built this way
# -----------------------------------------
# Wikimedia's API gateway rate-limits every client. As summarised by two
# independent secondary sources in 2026 (the official page,
# https://www.mediawiki.org/wiki/Wikimedia_APIs/Rate_limits, could not be
# opened from Claude's sandbox):
#
#     User-Agent without contact information ("unidentified")   ~ 10 requests / min
#     User-Agent with contact information (email, URL, user page) ~ 200 requests / min
#
# Run 1 (2026-09-30) sent one request per second with no contact in the
# User-Agent and received HTTP 429 at article 14 of 40; the old code slept
# 2-6 s instead of the server's Retry-After and kept nothing it had fetched.
# Now:
#   * the pace follows the client class: 7 s between requests without
#     --contact (8.6 / min), 1 s with it;
#   * HTTP 429 / 503 wait for the server's Retry-After (else 10, 20, 40, 80,
#     160 s); other transient failures wait 5, 10, 20 ... s; at most six
#     attempts per article, and a Retry-After above five minutes stops the run;
#   * the sidecar is written after every article, and a re-run skips every
#     item whose entry still matches its spec (`spec_sha`).
# No personal data is ever put in the User-Agent by default: a contact is
# sent only when the person running the script passes one with --contact.

API = "https://en.wikipedia.org/w/api.php"
UA_CLIENT = "TRIAGE-techqa-bot/0.5"
UA_PURPOSE = "M.Tech thesis research, Phase T"
DELAY_UNIDENTIFIED_S = 7.0     # < 10 requests per minute
DELAY_IDENTIFIED_S = 1.0       # far below 200 requests per minute
MIN_DELAY_S = 0.5              # --delay cannot go below this
MAX_ATTEMPTS = 6               # requests per article, first try included
BACKOFF_429_S = 10.0           # 429 / 503 without Retry-After: 10, 20, 40, ...
BACKOFF_TRANSIENT_S = 5.0      # network errors, other 5xx: 5, 10, 20, ...
RETRY_MARGIN_S = 1.0           # added to the server's Retry-After
MAX_WAIT_S = 300.0             # a longer requested wait stops the run (resume later)
RETRYABLE_HTTP = frozenset({429, 500, 502, 503, 504})
CONTACT_RE = re.compile(r"^(?:[^@\s]+@[^@\s]+\.[^@\s]+|https?://\S+|User:\S.*)$")
VERIFIED_STATUSES = ("verbatim", "located", "fuzzy")
FUZZY_MIN = 0.85
PAREN_RE = re.compile(r"\s*\([^()]*\)")
# Tokens after which a full stop does not end a sentence.
ABBREVIATIONS = frozenset({"i.e.", "e.g.", "lit.", "pl.", "cf.", "etc.", "approx.",
                           "vs.", "no.", "fig.", "st.", "dr.", "mr.", "mrs.", "c."})


def title_of(url: str) -> str:
    """'https://en.wikipedia.org/wiki/Brewster%27s_angle' -> "Brewster's angle"."""
    return unquote(url.rsplit("/wiki/", 1)[1]).replace("_", " ")


def permalink(title: str, revision: int) -> str:
    return (f"https://en.wikipedia.org/w/index.php?title="
            f"{quote(title.replace(' ', '_'))}&oldid={revision}")


class FetchError(RuntimeError):
    """An article could not be fetched; the message says why and what to do."""


class ArticleMissing(LookupError):
    """The API answered, and the article does not exist (a wrong spec URL)."""


def user_agent(contact: Optional[str] = None) -> str:
    """The User-Agent, in the format Wikimedia's policy asks for:
    'client/version (contact information) library/version'.

    Without a contact the client counts as unidentified - slower, but it
    works. The contact is only ever what the person running the script typed.
    """
    lib = f"Python-urllib/{sys.version_info[0]}.{sys.version_info[1]}"
    if contact is None:
        return f"{UA_CLIENT} ({UA_PURPOSE}; no contact given) {lib}"
    contact = contact.strip()
    if not CONTACT_RE.match(contact):
        raise ValueError("--contact must be an email address, an http(s) URL, or a wiki "
                         "user page written as 'User:Name'")
    return f"{UA_CLIENT} ({contact}; {UA_PURPOSE}) {lib}"


def retry_after_seconds(value: Optional[str], now: Optional[datetime] = None) -> Optional[float]:
    """Seconds to wait, from a Retry-After header: delta-seconds or an HTTP-date.
    None when the header is absent or unreadable."""
    if not value:
        return None
    value = value.strip()
    if value.isdigit():
        return float(value)
    try:
        when = email.utils.parsedate_to_datetime(value)
    except (TypeError, ValueError):
        return None
    if when.tzinfo is None:
        when = when.replace(tzinfo=timezone.utc)
    now = now or datetime.now(timezone.utc)
    return max(0.0, (when - now).total_seconds())


def fetch_page(title: str, agent: str, *, opener: Optional[Callable] = None,
               sleep: Optional[Callable[[float], None]] = None,
               log: Optional[Callable[[str], None]] = None) -> dict:
    """The current revision id and plain text of one article (MediaWiki API).

    One request per attempt, at most MAX_ATTEMPTS. HTTP 429 / 503 wait for
    the server's Retry-After (+1 s), else 10, 20, 40 ... s; network errors,
    cut-off responses and other 5xx wait 5, 10, 20 ... s. Anything else (403,
    404, an API error) is not retried. Raises ArticleMissing when the article
    does not exist, FetchError when it gives up. `opener`, `sleep` and `log`
    are injectable so that the tests never touch the network or the clock.
    """
    opener = opener or urlopen
    sleep = sleep or time.sleep
    log = log or say
    params = {"action": "query", "format": "json", "formatversion": "2",
              "redirects": "1", "prop": "revisions|extracts",
              "rvprop": "ids|timestamp", "explaintext": "1",
              "maxlag": "5",            # API etiquette: back off when replicas lag
              "titles": title}
    url = f"{API}?{urlencode(params)}"
    last = "no attempt made"
    for attempt in range(1, MAX_ATTEMPTS + 1):
        try:
            req = Request(url, headers={"User-Agent": agent, "Accept": "application/json"})
            with opener(req, timeout=30) as resp:
                payload = json.loads(resp.read().decode("utf-8"))
            err = payload.get("error")
            if err:
                code = str(err.get("code", ""))
                if code not in ("maxlag", "ratelimited"):
                    raise FetchError(f"{title!r}: API error {code!r}: {err.get('info', '')}")
                last = f"API error {code!r}"
                wait = BACKOFF_429_S * 2 ** (attempt - 1)
            else:
                page = payload["query"]["pages"][0]
                if page.get("missing") or page.get("invalid"):
                    raise ArticleMissing(f"Wikipedia has no article titled {title!r}")
                rev = page["revisions"][0]
                return {"title": page["title"], "revision": int(rev["revid"]),
                        "timestamp": rev["timestamp"], "extract": page.get("extract") or ""}
        except (FetchError, ArticleMissing):
            raise
        except HTTPError as exc:                     # before URLError: it is a subclass
            last = f"HTTP {exc.code} {exc.reason}"
            if exc.code not in RETRYABLE_HTTP:
                hint = (" - Wikimedia refused this client; see --contact in --help"
                        if exc.code == 403 else "")
                raise FetchError(f"{title!r}: {last}{hint}") from None
            if exc.code in (429, 503):
                asked = retry_after_seconds(exc.headers.get("Retry-After") if exc.headers else None)
                wait = (asked + RETRY_MARGIN_S if asked is not None
                        else BACKOFF_429_S * 2 ** (attempt - 1))
            else:
                wait = BACKOFF_TRANSIENT_S * 2 ** (attempt - 1)
        except (URLError, OSError, http.client.HTTPException, ValueError,
                KeyError, IndexError, TypeError, AttributeError) as exc:
            # network trouble, a timeout, a cut-off or malformed response
            last = f"{type(exc).__name__}: {exc}"
            wait = BACKOFF_TRANSIENT_S * 2 ** (attempt - 1)
        if attempt == MAX_ATTEMPTS:
            break
        if wait > MAX_WAIT_S:
            raise FetchError(f"{title!r}: {last}; Wikipedia asks to wait {wait:.0f} s, "
                             f"so run the same command again later")
        log(f"           {title}: {last} - waiting {wait:.0f} s "
            f"(attempt {attempt} of {MAX_ATTEMPTS})")
        sleep(wait)
    raise FetchError(f"{title!r}: gave up after {MAX_ATTEMPTS} attempts ({last})")


def _fold(text: str) -> str:
    return techqa.typographic_fold(text).lower()


def _fold_noparen(text: str) -> str:
    """Folded text with every parenthetical group removed, nested ones too
    ("(from Greek (telos) 'end')" goes in two passes)."""
    out = _fold(text)
    while True:
        stripped = PAREN_RE.sub("", out)
        if stripped == out:
            break
        out = stripped
    return " ".join(out.split())


# A section heading in the API's plain text, on a line of its own:
# "== Overview ==", "=== Structure ===".
HEADING_LINE_RE = re.compile(r"^[ \t]*={2,}[^=\n]+={2,}[ \t]*$", re.M)


def split_sentences(text: str) -> List[str]:
    """Sentences of an article's plain text, split only OUTSIDE parentheses
    and brackets, and never after a common abbreviation ("lit.", "i.e.").

    A naive splitter cuts "Apoptosis (from Ancient Greek ..., lit. 'falling
    off') is a form ..." inside the parenthesis, so the located window would
    start mid-sentence and lose the answer word. Section headings end a
    sentence and are dropped (T1 run 3 printed "... in 2009. == Overview ==
    The sequence of RNA ..." as one sentence).
    """
    out: List[str] = []
    for block in HEADING_LINE_RE.split(text):
        out.extend(_split_block(block))
    return out


def _split_block(text: str) -> List[str]:
    """split_sentences() for text without section headings."""
    text = " ".join(text.replace("\n", " ").split())
    out, start, depth = [], 0, 0
    for i, ch in enumerate(text):
        if ch in "([":
            depth += 1
        elif ch in ")]":
            depth = max(0, depth - 1)
        elif ch in ".!?:" and depth == 0 and i + 1 < len(text) and text[i + 1] == " ":
            nxt = text[i + 2:i + 3]
            last_word = text[start:i + 1].rsplit(" ", 1)[-1].lower()
            if nxt and (nxt.isupper() or nxt.isdigit() or nxt in "\"'([") \
                    and last_word not in ABBREVIATIONS:
                out.append(text[start:i + 1].strip())
                start = i + 2
    tail = text[start:].strip()
    if tail:
        out.append(tail)
    return out


def locate_excerpt(excerpt: str, article_text: str, max_window: int = 5):
    """Find one stored excerpt in an article's plain text.

    Returns (status, text, score). `text` is the ARTICLE's own sentences that
    contain the excerpt, so what gets stored is the source's wording, never
    the cached copy's. Tried in order:

      verbatim  the excerpt occurs in a window of <= 5 sentences once quotes,
                dashes and spacing are folded;
      located   it occurs once parenthetical groups - pronunciations,
                etymologies, citations - are removed from both sides;
      fuzzy     a window matches with SequenceMatcher ratio >= 0.85;
      failed    none of the above: fix the spec by hand.
    """
    sentences = split_sentences(article_text)
    folded = [_fold(s) for s in sentences]
    stripped = [_fold_noparen(s) for s in sentences]
    target, target_np = _fold(excerpt), _fold_noparen(excerpt)

    def windows():
        for size in range(1, max_window + 1):
            for i in range(0, len(sentences) - size + 1):
                yield i, i + size

    for i, j in windows():
        if target in " ".join(folded[i:j]):
            return "verbatim", " ".join(sentences[i:j]), 1.0
    for i, j in windows():
        if target_np and target_np in " ".join(stripped[i:j]):
            return "located", " ".join(sentences[i:j]), 1.0
    best = ("failed", "", 0.0)
    target_words = set(target_np.split())
    for i, j in windows():
        cand = " ".join(stripped[i:j])
        cand_words = set(cand.split())
        if not target_words or len(target_words & cand_words) / len(target_words) < 0.5:
            continue
        score = difflib.SequenceMatcher(None, target_np, cand).ratio()
        if score > best[2]:
            best = ("fuzzy" if score >= FUZZY_MIN else "failed",
                    " ".join(sentences[i:j]), score)
    return best


def locate_passage(stored: str, article_text: str):
    """All excerpts of one stored passage (joined by ' [...] ')."""
    parts = [p.strip() for p in stored.split(techqa.EXCERPT_SEP.strip()) if p.strip()]
    found = [locate_excerpt(p, article_text) for p in parts]
    order = {"verbatim": 0, "located": 1, "fuzzy": 2, "failed": 3}
    status = max((f[0] for f in found), key=order.__getitem__)
    score = min(f[2] for f in found)
    text = techqa.EXCERPT_SEP.join(f[1] for f in found) if status != "failed" else ""
    return status, text, score


LEAD_SENTENCES = 8
LEAD_MAX_CHARS = 1500


def article_lead(article_text: str, n: int = LEAD_SENTENCES,
                 max_chars: int = LEAD_MAX_CHARS) -> str:
    """The article's lead section - the text before its first heading - cut
    to `n` sentences and `max_chars` characters: what a person needs in order
    to rewrite a spec whose passage was not found. (T1 run 3 printed it, and
    bio_00012 was written from it.)"""
    section = HEADING_LINE_RE.split(article_text, maxsplit=1)[0]
    sentences = split_sentences(section) or split_sentences(article_text)
    lead = " ".join(sentences[:n])
    return lead if len(lead) <= max_chars else lead[:max_chars].rsplit(" ", 1)[0] + " ..."


def best_window(stored: str, article_text: str) -> Optional[str]:
    """For a failed passage: the article window closest to the excerpt that
    was not found (None when no window shares half of its words)."""
    parts = [p.strip() for p in stored.split(techqa.EXCERPT_SEP.strip()) if p.strip()]
    worst = min((locate_excerpt(p, article_text) for p in parts), key=lambda f: f[2])
    return worst[1] or None


def canonical_url(title: str) -> str:
    """The article URL for a title as the API returns it (redirects resolved),
    in the same style as the spec URLs."""
    return "https://en.wikipedia.org/wiki/" + quote(title.replace(" ", "_"), safe="()'_,:!")


def spec_sha(spec: dict) -> str:
    """Fingerprint of what a sidecar entry was verified against: the article
    URL, the stored passage and the gold answers. When a spec changes, its
    old entry no longer counts, so a stale revision or passage can never be
    attached to a changed item."""
    src = spec["source"]
    blob = json.dumps([src["url"], src["passage"], list(spec["gold_answers"])],
                      ensure_ascii=False, separators=(",", ":"))
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()


def current_entries(specs: Sequence[dict], sidecar: Dict[str, dict]) -> Dict[str, dict]:
    """The sidecar entries that still belong to the current grounded specs."""
    want = {s["qid"]: spec_sha(s) for s in specs if s["kind"] == "grounded"}
    return {q: e for q, e in sidecar.items()
            if q in want and e.get("spec_sha") == want[q]}


def verify_online(specs: Sequence[dict], agent: str, delay: float, *,
                  refetch: bool = False, path: Path = SIDECAR_PATH,
                  opener: Optional[Callable] = None,
                  sleep: Optional[Callable[[float], None]] = None,
                  log: Optional[Callable[[str], None]] = None,
                  ) -> Tuple[Dict[str, dict], Optional[str]]:
    """Fetch, locate and pin every grounded item; save after every article.

    Items whose sidecar entry still matches their spec are kept without a
    request (unless `refetch`). Returns (entries for the current specs, None)
    when every item has an entry, or (entries so far, reason) when a fetch
    gave up - the entries so far are already on disk, so running the same
    command again resumes at the first missing item.
    """
    sleep = sleep or time.sleep
    log = log or say
    today = datetime.now(timezone.utc).strftime("%Y-%m-%d")
    grounded = [s for s in specs if s["kind"] == "grounded"]
    sidecar = current_entries(specs, read_sidecar(path))
    # Only VERIFIED entries are kept. A failed one is fetched again on every
    # run: the article may have changed, and a fresh copy of its lead is what
    # a person needs to repair the spec.
    kept = {q for q, e in sidecar.items() if e.get("status") in VERIFIED_STATUSES}
    todo = grounded if refetch else [s for s in grounded if s["qid"] not in kept]
    log(f"  {len(grounded)} grounded items: {len(grounded) - len(todo)} already pinned "
        f"and kept, {len(todo)} to fetch")
    if todo:
        log(f"  one request every {delay:g} s: about {max(1, round(len(todo) * delay / 60))} "
            f"min; progress is saved after every article")
    pages: Dict[str, Optional[dict]] = {}
    requested = False
    for n, spec in enumerate(todo, 1):
        title = title_of(spec["source"]["url"])
        if title not in pages:
            if requested:
                sleep(delay)                          # pace: one article per `delay`
            requested = True
            try:
                pages[title] = fetch_page(title, agent, opener=opener, sleep=sleep, log=log)
            except ArticleMissing:
                pages[title] = None
            except FetchError as exc:
                if sidecar or path.exists():          # never create an empty sidecar
                    write_sidecar(sidecar, path)
                return sidecar, f"stopped at item {n} of {len(todo)} ({spec['qid']}): {exc}"
        page = pages[title]
        if page is None:
            entry = {"title": title, "revision": None, "timestamp": None,
                     "retrieved": today, "status": "failed", "score": 0.0,
                     "passage": None, "permalink": None,
                     "note": "Wikipedia has no article with this title - fix the spec URL"}
        else:
            status, text, score = locate_passage(spec["source"]["passage"], page["extract"])
            entry = {"title": page["title"], "revision": page["revision"],
                     "timestamp": page["timestamp"], "retrieved": today,
                     "status": status, "score": round(score, 4),
                     "passage": text or None,
                     "permalink": permalink(page["title"], page["revision"])}
            if status == "failed":
                entry["note"] = ("the stored passage is not in this revision of the "
                                 "article - its lead is saved here as 'lead'")
            elif not techqa.matches_text(spec["gold_answers"], text):
                entry["status"] = "failed"
                entry["note"] = "passage located, but the answer is not in the located text"
            if entry["status"] == "failed":
                # Diagnostics, so the spec can be repaired from the article's
                # own current wording rather than from memory or a cache.
                entry["lead"] = article_lead(page["extract"])
                entry["best_window"] = best_window(spec["source"]["passage"], page["extract"])
        entry["spec_sha"] = spec_sha(spec)
        sidecar[spec["qid"]] = entry
        write_sidecar(sidecar, path)                  # after every article: a stop loses nothing
        log(f"    {n:2d}/{len(todo)}  {spec['qid']:<11} {entry['status']:<8} "
            f"score {entry['score']:.3f}  rev {entry['revision']}  {entry['title']}")
    return sidecar, None


def write_sidecar(sidecar: Dict[str, dict], path: Path = SIDECAR_PATH) -> None:
    """Atomic write (temporary file, then replace), so an interrupted run can
    never leave a half-written sidecar behind."""
    path.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(sidecar, ensure_ascii=False, indent=1, sort_keys=True) + "\n"
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_bytes(text.encode("utf-8"))
    os.replace(tmp, path)


# ===========================================================================
# The LOCKs
# ===========================================================================

def lock_split(items: List[dict]) -> Tuple[List[str], List[str]]:
    """L2. Returns (failures, warnings)."""
    fails, warns = [], []
    for where, code, msg in techqa.check_split(items, per_domain=PER_DOMAIN):
        (warns if code.startswith("warn.") else fails).append(f"{where}: {code} - {msg}")
    for domain, mix in KIND_MIX.items():
        got = {}
        for it in items:
            if it["domain"] == domain:
                k = it["source"]["kind"]
                got[k] = got.get(k, 0) + 1
        if got != mix:
            fails.append(f"{domain}: kind mix {got}, expected {mix}")
    return fails, warns


def lock_loader(items: List[dict]) -> Tuple[List[str], Dict[str, list]]:
    """L3. Load every domain back through src/data.py."""
    fails, loaded = [], {}
    for domain in techqa.DOMAINS:
        name = techqa.DATASET_PREFIX + domain
        recs = data.load_records(name, split=SPLIT)
        loaded[name] = recs
        want = [it["qid"] for it in items if it["domain"] == domain]
        got = [r.qid for r in recs]
        if got != want:
            fails.append(f"{name}: loaded qids {got} != file order {want}")
        for r in recs:
            if r.dataset != name or r.split != SPLIT or not r.gold_answers:
                fails.append(f"{name}/{r.qid}: bad record ({r.dataset}, {r.split})")
    return fails, loaded


def lock_prompt_guard(loaded: Dict[str, list]) -> List[str]:
    """L4. The real prompt builder and the real leakage guard."""
    fails = []
    for recs in loaded.values():
        for r in recs:
            try:
                prompt = data.build_prompt_text(r.question, r.choices)
                data.assert_evidence_withheld(prompt, r)
            except AssertionError as exc:
                fails.append(f"{r.qid}: {exc}")
            if not prompt.endswith("Answer as briefly as possible."):
                fails.append(f"{r.qid}: unexpected prompt format")
    return fails


def lock_data_quality(loaded: Dict[str, list]) -> List[str]:
    """L5. `clean_records` must keep every TechQA record unchanged."""
    fails = []
    for name, recs in loaded.items():
        before = [dataclasses.asdict(r) for r in recs]
        kept, excluded, _report = data_quality.clean_records(
            [dataclasses.replace(r, gold_answers=list(r.gold_answers)) for r in recs])
        if excluded or [dataclasses.asdict(r) for r in kept] != before:
            fails.append(f"{name}: clean_records excluded {len(excluded)} or changed records")
    return fails


def lock_provenance(items: List[dict], sidecar: Dict[str, dict]) -> Tuple[str, List[str]]:
    """L6. Every grounded item needs a pinned revision."""
    grounded = [it for it in items if it["source"]["kind"] == "grounded"]
    pinned = [it for it in grounded if it["source"]["revision"]]
    failed = [f"{q}: {e.get('status')} (score {e.get('score')})"
              + (f" - {e['note']}" if e.get("note") else "")
              for q, e in sorted(sidecar.items()) if e.get("status") not in VERIFIED_STATUSES]
    if failed:
        return "FAIL", failed
    if len(pinned) == len(grounded):
        return "PASS", []
    return "PENDING", [f"{len(pinned)}/{len(grounded)} grounded items have a pinned "
                       f"revision - run with --verify-online (it resumes where it stopped)"]


# ===========================================================================
# Review sheet and summaries
# ===========================================================================

def overlap(question: str, passage: str) -> float:
    """Share of the question's content words that also occur in the passage."""
    q = {w for w in gm.normalise(question).split() if w not in gm.STOP}
    p = set(gm.normalise(passage).split())
    return len(q & p) / len(q) if q else 0.0


def review_markdown(items: List[dict], problems: Dict[str, list]) -> str:
    out = ["# TechQA T1 style pilot - review sheet", "",
           "Approve the **style**, **difficulty** and **answer length**. For each item: "
           "is the question closed-book answerable by an expert, is the gold right and "
           "complete, and is the answer short and specific? Mark changes by qid.", "",
           "Grounded passages: Wikipedia, CC BY-SA 4.0. A passage marked *(locator)* is "
           "the cached copy read on 2026-09-30; after `--verify-online` it is the "
           "article's own text at the pinned revision.", ""]
    for domain in techqa.DOMAINS:
        group = [it for it in items if it["domain"] == domain]
        kinds = {}
        for it in group:
            kinds[it["source"]["kind"]] = kinds.get(it["source"]["kind"], 0) + 1
        out += [f"## {domain} ({len(group)}) - " +
                ", ".join(f"{v} {k}" for k, v in kinds.items()), ""]
        for it in group:
            src, gen = it["source"], it["generator"]
            flag = "" if not problems.get(it["qid"]) else "  **[FAILS A CHECK]**"
            out.append(f"### {it['qid']} - {src['kind']} - {it['subdomain']}{flag}")
            out.append("")
            if src["kind"] == "executed":
                out += ["**Q:**", "", "````text", it["question"], "````", ""]
            else:
                out += [f"**Q:** {it['question']}", ""]
            golds = it["gold_answers"]
            out.append(f"**A:** `{golds[0] if golds else '(none)'}`" +
                       (f"  - aliases: {', '.join(golds[1:])}" if len(golds) > 1 else ""))
            if src["kind"] == "grounded":
                pinned = src["revision"]
                where = (f"[{src['title']}]({permalink(src['title'], pinned)}) (rev {pinned})"
                         if pinned else f"[{src['title']}]({src['url']}) *(locator)*")
                out += ["", f"**Source:** {where}, {src['license']}",
                        f"**Passage:** {src['passage']}",
                        f"*question-passage word overlap: {overlap(it['question'], src['passage']):.2f}*"]
            elif src["kind"] == "computed":
                params = ", ".join(f"{k}={v}" for k, v in gen["params"].items())
                out += ["", f"**Template:** `{gen['template_id']}`, seed {gen['seed']}; "
                            f"formula `{it['checks'].get('formula')}`; params {params}; "
                            f"unit `{it['unit'] or '(none)'}`, tolerance {it['tolerance']}"]
            else:
                out += ["", f"**Gold by execution** under PYTHONHASHSEED "
                            f"{gen['params']['hash_seeds']}"]
            for code, msg in problems.get(it["qid"], []):
                out.append(f"- FAIL `{code}`: {msg}")
            out.append("")
    return "\n".join(out) + "\n"


def domain_summary(items: List[dict]) -> List[str]:
    rows = ["    domain        items  grounded computed executed  ans.words  q.words  overlap"]
    for domain in techqa.DOMAINS:
        group = [it for it in items if it["domain"] == domain]
        kinds = {k: sum(1 for it in group if it["source"]["kind"] == k) for k in techqa.KINDS}
        aw = sum(techqa.word_count(it["gold_answers"][0]) for it in group if it["gold_answers"])
        qw = sum(techqa.word_count(techqa.question_prose(it)) for it in group)
        g = [overlap(it["question"], it["source"]["passage"]) for it in group
             if it["source"]["kind"] == "grounded"]
        ov = f"{sum(g) / len(g):.2f}" if g else "   -"
        rows.append(f"    {domain:<13} {len(group):5d}  {kinds['grounded']:8d} "
                    f"{kinds['computed']:8d} {kinds['executed']:8d}  "
                    f"{aw / max(1, len(group)):9.1f}  {qw / max(1, len(group)):7.1f}  {ov:>7}")
    return rows


# ===========================================================================
# Main
# ===========================================================================

def read_manifest(path: Path = MANIFEST_PATH) -> Dict[str, str]:
    """{relative path: sha256} from the previous build's manifest, if any."""
    out: Dict[str, str] = {}
    if path.exists():
        for line in path.read_text(encoding="utf-8").splitlines():
            sha, _, rel = line.partition("  ")
            if sha and rel:
                out[rel.strip()] = sha.strip()
    return out


def _rel(path: Path) -> str:
    return path.relative_to(REPO_ROOT).as_posix()


def lock_reproducible(out_sha: str, specs_sha: str, sidecar_sha: Optional[str],
                      previous: Dict[str, str]) -> Tuple[str, str]:
    """L7. Without sidecar entries (`sidecar_sha` None): the sandbox build's
    sha256. With them: the previous build from the same specs and the same
    sidecar file, read from its manifest, if there was one."""
    if sidecar_sha is None:
        if out_sha == EXPECTED_OFFLINE_SHA256:
            return "PASS", "byte-identical to Claude's sandbox build"
        return "FAIL", f"sha256 {out_sha} != expected {EXPECTED_OFFLINE_SHA256}"
    same_inputs = (previous.get(_rel(SPECS_PATH)) == specs_sha
                   and previous.get(_rel(SIDECAR_PATH)) == sidecar_sha
                   and _rel(OUT_JSONL) in previous)
    if not same_inputs:
        return "n/a", ("first build with this sidecar - the next plain run "
                       "checks that it rebuilds byte for byte")
    if previous[_rel(OUT_JSONL)] == out_sha:
        return "PASS", "identical to the previous build from the same specs and sidecar"
    return "FAIL", (f"sha256 {out_sha} != {previous[_rel(OUT_JSONL)]} from the previous "
                    f"build with the same specs and sidecar")


def run(verify: bool, agent: str = "", delay: float = DELAY_UNIDENTIFIED_S,
        refetch: bool = False) -> int:
    say("=" * 78)
    say("  TRIAGE - Phase T, step T1: TechQA style pilot + loader LOCK")
    say("  " + datetime.now().strftime("%Y-%m-%d %H:%M:%S"))
    say("=" * 78)
    specs = read_specs()
    specs_sha = techqa.sha256_file(SPECS_PATH)
    say(f"  specs    : {SPECS_PATH}  ({len(specs)} items, sha256 {specs_sha[:16]}...)")
    say(f"  python   : {sys.version.split()[0]}")
    previous = read_manifest()

    stopped = None
    if verify:
        say("")
        say("  VERIFY ONLINE")
        say(f"  api      : {API}")
        say(f"  agent    : {agent}")
        _, stopped = verify_online(specs, agent, delay, refetch=refetch)
        if stopped:
            say(f"  STOPPED  : {stopped}")
            say("             everything verified so far is saved; run the same "
                "command again to resume")
    sidecar = current_entries(specs, read_sidecar())
    say(f"  sidecar  : {SIDECAR_PATH.name}, {len(sidecar)} entries for the current specs"
        if sidecar else "  sidecar  : absent")

    items = build_items(specs, sidecar)
    problems = attach_item_checks(items)
    out_sha = techqa.write_jsonl(OUT_JSONL, items)
    say(f"  output   : {OUT_JSONL}  (sha256 {out_sha[:16]}...)")

    l1_fail = {q: p for q, p in problems.items() if p}
    l2_fail, l2_warn = lock_split(items)
    l3_fail, loaded = lock_loader(items)
    l4_fail = lock_prompt_guard(loaded)
    l5_fail = lock_data_quality(loaded)
    l6_status, l6_notes = lock_provenance(items, sidecar)
    sidecar_sha = techqa.sha256_file(SIDECAR_PATH) if sidecar else None
    l7_status, l7_note = lock_reproducible(out_sha, specs_sha, sidecar_sha, previous)

    say("")
    say("=" * 78)
    say("  LOCKS")
    say(f"    L1 per-item rules      {len(items) - len(l1_fail):3d}/{len(items)} pass")
    for q, p in l1_fail.items():
        for code, msg in p:
            say(f"         {q}: {code} - {msg}")
    say(f"    L2 split rules         {'PASS' if not l2_fail else 'FAIL'}"
        f"   ({len(l2_warn)} warning(s))")
    for m in l2_fail + [f"(warning) {w}" for w in l2_warn]:
        say(f"         {m}")
    say(f"    L3 loader              {'PASS' if not l3_fail else 'FAIL'}"
        f"   ({sum(len(v) for v in loaded.values())} records via data.load_records)")
    for m in l3_fail:
        say(f"         {m}")
    say(f"    L4 prompt + guard      {'PASS' if not l4_fail else 'FAIL'}")
    for m in l4_fail:
        say(f"         {m}")
    say(f"    L5 data_quality        {'PASS' if not l5_fail else 'FAIL'}")
    for m in l5_fail:
        say(f"         {m}")
    say(f"    L6 provenance          {l6_status}")
    for m in l6_notes:
        say(f"         {m}")
    for q, e in sorted(sidecar.items()):
        if e.get("status") == "failed" and e.get("lead"):
            say(f"         {q}: the live lead of {e['title']!r} (rev {e['revision']}) is")
            for line in textwrap.wrap(e["lead"], width=64):
                say(f"             {line}")
    say(f"    L7 reproducible build  {l7_status}   ({l7_note})")

    say("")
    say("  PER DOMAIN (answer words = canonical answer; overlap = question words")
    say("  found in the grounded passage, high means retrieval is easy)")
    for row in domain_summary(items):
        say(row)

    REVIEW_PATH.write_bytes(review_markdown(items, problems).encode("utf-8"))
    manifest = [f"{specs_sha}  {_rel(SPECS_PATH)}", f"{out_sha}  {_rel(OUT_JSONL)}"]
    if SIDECAR_PATH.exists():
        manifest.append(f"{techqa.sha256_file(SIDECAR_PATH)}  {_rel(SIDECAR_PATH)}")
    MANIFEST_PATH.write_bytes(("\n".join(manifest) + "\n").encode("utf-8"))

    hard_fail = bool(l1_fail or l2_fail or l3_fail or l4_fail or l5_fail
                     or l6_status == "FAIL" or l7_status == "FAIL")
    say("")
    say("=" * 78)
    if hard_fail:
        say("  STATUS: FAIL - fix the items or code listed above, then re-run.")
    elif l6_status == "PENDING":
        say("  STATUS: PASS (offline) - provenance PENDING"
            + (" (verification stopped early; progress saved)." if stopped else "."))
        say("  Next: python scripts\\stepT1_style_pilot.py --verify-online   (resumes)")
    else:
        say("  STATUS: PASS - all seven LOCKs. Style approval by Ankur remains.")
    say(f"    review sheet : {REVIEW_PATH}")
    say(f"    manifest     : {MANIFEST_PATH}")
    say("=" * 78)
    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    REPORT_PATH.write_bytes(("\n".join(_lines) + "\n").encode("utf-8"))
    print(f"\nSaved to {REPORT_PATH}")
    if hard_fail:
        return 1
    return 2 if stopped else 0


# ===========================================================================
# --test: regression tests
# ===========================================================================

def fingerprint(path: Path, name: str, marker: str = "# [TechQA]") -> str:
    """sha256 of one top-level function / class / assignment's source.

    Docstrings and lines carrying `marker` are excluded; line endings and
    trailing spaces are normalised. Identical fingerprints mean the code
    TriviaQA and HotpotQA run through did not change by a single character.
    """
    text = Path(path).read_bytes().decode("utf-8").replace("\r\n", "\n")
    lines = text.split("\n")
    node = None
    for n in ast.parse(text).body:
        if isinstance(n, (ast.FunctionDef, ast.ClassDef)) and n.name == name:
            node = n
        elif isinstance(n, ast.Assign) and any(getattr(t, "id", None) == name
                                               for t in n.targets):
            node = n
    if node is None:
        raise KeyError(name)
    drop = set()
    body = getattr(node, "body", None)
    if body and isinstance(body[0], ast.Expr) and isinstance(body[0].value, ast.Constant) \
            and isinstance(body[0].value.value, str):
        drop = set(range(body[0].lineno, body[0].end_lineno + 1))
    kept = [lines[i - 1].rstrip() for i in range(node.lineno, node.end_lineno + 1)
            if i not in drop and marker not in lines[i - 1]]
    return hashlib.sha256("\n".join(kept).encode("utf-8")).hexdigest()


def _item(**over) -> dict:
    """A valid grounded item for the rule tests; override fields per test."""
    base = {
        "qid": "phy_09999", "domain": "physics", "subdomain": "test",
        "question": "Which law states that the induced current opposes the change that produced it?",
        "gold_answers": ["Lenz's law", "Lenz law"], "answer_type": "term",
        "numeric_value": None, "unit": None, "tolerance": None,
        "source": {"kind": "grounded", "title": "Lenz's law",
                   "url": "https://en.wikipedia.org/wiki/Lenz's_law",
                   "license": "CC BY-SA 4.0",
                   "passage": "Lenz's law states that the magnetic field created by the "
                              "induced current opposes changes in the initial magnetic field.",
                   "revision": None, "accessed": "2026-09-30"},
        "generator": {"method": GROUNDED_METHOD, "template_id": None, "seed": None,
                      "params": None},
        "checks": {}, "verified_by_human": None}
    for k, v in over.items():
        if k in ("source", "generator"):
            base[k] = {**base[k], **v}
        else:
            base[k] = v
    return base


def _codes(item: dict) -> set:
    return {c for c, _ in techqa.check_item(item)}


class TestDataPyUnchanged(unittest.TestCase):
    """src/data.py: the Phase C code paths are untouched."""

    def test_fingerprints(self):
        path = REPO_ROOT / "src" / "data.py"
        for name, want in DATA_PY_FINGERPRINTS.items():
            with self.subTest(function=name):
                self.assertEqual(fingerprint(path, name), want)

    def test_qarecord_fields(self):
        fields = dataclasses.fields(data.QARecord)
        self.assertEqual([f.name for f in fields], QARECORD_FIELDS)
        rec = data.QARecord(dataset="d", qid="q", question="x")
        self.assertEqual((rec.gold_answers, rec.choices, rec.evidence_titles,
                          rec.evidence_passages, rec.split),
                         ([], None, [], [], "validation"))

    def test_specs_unchanged(self):
        self.assertEqual(sorted(data.SPECS), ["commonsenseqa", "hotpotqa", "triviaqa"])
        self.assertEqual(data.SPECS["triviaqa"][:2], ("mandarjoshi/trivia_qa", "rc.nocontext"))
        self.assertEqual(data.SPECS["hotpotqa"][:2], ("hotpotqa/hotpot_qa", "distractor"))
        self.assertEqual(data.SPECS["commonsenseqa"][:2], ("tau/commonsense_qa", None))

    def test_cached_records_identical(self):
        """Every data/raw cache on this machine loads back byte for byte."""
        rx = re.compile(r"^(triviaqa|hotpotqa|commonsenseqa)_(.+)_(all|\d+)_(\d+)\.json$")
        files = [p for p in sorted(config.RAW_DIR.glob("*.json")) if rx.match(p.name)]
        if not files:
            self.skipTest(f"no TriviaQA/HotpotQA/CSQA cache files in {config.RAW_DIR}")
        for p in files:
            name, split, n, seed = rx.match(p.name).groups()
            with self.subTest(cache=p.name):
                recs = data.load_records(name, n=None if n == "all" else int(n),
                                         seed=int(seed), split=split)
                self.assertEqual([r.to_json() for r in recs],
                                 json.loads(p.read_text(encoding="utf-8")))

    def test_unknown_names_raise(self):
        with self.assertRaises(ValueError):
            data.load_records("no_such_dataset")
        with self.assertRaises(ValueError):
            data.load_records("techqa_astrology", split=SPLIT)

    def test_techqa_needs_explicit_split(self):
        with self.assertRaises(ValueError) as ctx:
            data.load_records("techqa_physics")          # default split "validation"
        self.assertIn("split", str(ctx.exception))


class TestTechqaLoader(unittest.TestCase):
    """The local-JSONL branch of load_records, on a temporary split."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.path = Path(self.tmp.name) / "unit.jsonl"
        items = [_item(qid=f"phy_0900{i}") for i in range(1, 6)]
        items.append(_item(qid="chem_09001", domain="chemistry"))
        techqa.write_jsonl(self.path, items)
        techqa.SPLITS["unit_test"] = str(self.path)          # absolute path wins
        self.addCleanup(techqa.SPLITS.pop, "unit_test", None)
        self.addCleanup(self.tmp.cleanup)

    def test_load_filters_domain(self):
        recs = data.load_records("techqa_physics", split="unit_test")
        self.assertEqual([r.qid for r in recs], [f"phy_0900{i}" for i in range(1, 6)])
        r = recs[0]
        self.assertEqual((r.dataset, r.split), ("techqa_physics", "unit_test"))
        self.assertEqual(r.evidence_titles, ["Lenz's law"])
        self.assertTrue(r.evidence_passages[0].startswith("Lenz's law: "))

    def test_sampling_is_seeded(self):
        a = data.load_records("techqa_physics", n=3, seed=7, split="unit_test")
        b = data.load_records("techqa_physics", n=3, seed=7, split="unit_test")
        self.assertEqual([r.qid for r in a], [r.qid for r in b])
        self.assertEqual(len(a), 3)
        self.assertEqual([r.qid for r in a], sorted(r.qid for r in a))

    def test_guard_accepts_and_catches(self):
        r = data.load_records("techqa_physics", split="unit_test")[0]
        prompt = data.build_prompt_text(r.question, r.choices)
        data.assert_evidence_withheld(prompt, r)                       # no leak
        leaked = prompt + "\n" + r.evidence_passages[0]
        with self.assertRaises(AssertionError):
            data.assert_evidence_withheld(leaked, r)

    def test_malformed_row_raises(self):
        bad = _item(qid="phy_09009")
        bad["gold_answers"] = []
        techqa.write_jsonl(self.path, [bad])
        with self.assertRaises(ValueError):
            data.load_records("techqa_physics", split="unit_test")

    def test_data_quality_keeps_everything(self):
        recs = data.load_records("techqa_physics", split="unit_test")
        kept, excluded, _ = data_quality.clean_records(recs)
        self.assertEqual((len(kept), len(excluded)), (5, 0))


class TestItemRules(unittest.TestCase):
    """techqa.check_item catches every rule of the brief."""

    def test_valid_item_passes(self):
        self.assertEqual(techqa.check_item(_item()), [])

    def test_leak_phrase(self):
        it = _item(question="Which law, Lenz's law, says the induced current opposes change?")
        self.assertIn("leak.phrase", _codes(it))

    def test_leak_all_words(self):
        it = _item(question="Which law, named after Lenz, says the induced current opposes change?")
        self.assertIn("leak.words", _codes(it))

    def test_yes_no_answer_and_question(self):
        self.assertIn("answer.yes_no", _codes(_item(gold_answers=["yes"])))
        self.assertIn("question.yes_no",
                      _codes(_item(question="Is the induced current opposed by Lenz's rule?")))

    def test_answer_too_long(self):
        it = _item(gold_answers=["the law of electromagnetic induction by Lenz"])
        self.assertIn("answer.too_long", _codes(it))

    def test_deixis(self):
        it = _item(question="According to the passage, which law describes induced currents?")
        self.assertIn("question.deixis", _codes(it))

    def test_untestable(self):
        it = _item(gold_answers=["fm"], question="Which radio band has less noise?",
                   source={"passage": "FM radio is inherently less subject to noise than AM radio fm."})
        self.assertIn("distinct.untestable", _codes(it))

    def test_answer_must_be_in_passage(self):
        it = _item(source={"passage": "Faraday's law describes the induced voltage in any coil."})
        self.assertIn("grounded.not_in_passage", _codes(it))

    def test_license_allow_list(self):
        self.assertIn("grounded.license",
                      _codes(_item(source={"license": "CC BY-NC-SA 4.0"})))

    def test_qid_prefix(self):
        self.assertIn("schema.prefix", _codes(_item(qid="chem_09999")))


class TestTemplates(unittest.TestCase):
    """Computed items: deterministic, two routes agree, rules hold."""

    def test_deterministic(self):
        for tid in tt.REGISTRY:
            self.assertEqual(tt.instantiate(tid, 5), tt.instantiate(tid, 5))

    def test_every_template_many_seeds(self):
        for tid, t in tt.REGISTRY.items():
            for seed in range(60):
                spec = {"qid": f"{techqa.PREFIX[t.domain]}_0{seed:04d}",
                        "domain": t.domain, "kind": "computed",
                        "template_id": tid, "seed": seed}
                item = build_computed(spec)
                with self.subTest(template=tid, seed=seed):
                    self.assertEqual(techqa.check_item(item), [])

    def test_rounding(self):
        self.assertEqual(tt.round_half_up(Fraction(2675, 1000), 2), Decimal("2.68"))
        self.assertEqual(tt.round_half_up(2.675, 2), Decimal("2.68"))
        self.assertTrue(tt.on_rounding_boundary(Fraction(5265, 10), 0))
        self.assertFalse(tt.on_rounding_boundary(Fraction(5266, 10), 0))

    def test_aliases(self):
        self.assertEqual(tt.aliases("12500", ("{v} J",)),
                         ["12500", "12,500", "12500 J", "12,500 J"])
        self.assertEqual(tt.aliases("340.0", ()), ["340.0", "340"])


class TestSandbox(unittest.TestCase):

    def test_known_outputs(self):
        self.assertEqual(sb.execute("print(int('777', 8))").output, "511")
        self.assertEqual(sb.execute("print(f'{37:08b}')").output, "00100101")

    def test_hash_seed_nondeterminism_is_caught(self):
        r = sb.execute("print({'apple', 'kiwi', 'fig', 'plum', 'pear', 'lime'})")
        self.assertFalse(r.ok)
        self.assertIn("differs", r.detail)

    def test_static_check(self):
        self.assertTrue(sb.static_check("import os\nprint(os.getcwd())"))
        self.assertTrue(sb.static_check("print(open('x').read())"))
        self.assertEqual(sb.static_check("import math\nprint(math.pi)"), [])

    def test_timeout(self):
        r = sb.run_snippet("while True:\n    pass", 0, timeout=1.0)
        self.assertTrue(r.timed_out)


class TestPassageLocator(unittest.TestCase):
    """--verify-online matching, offline."""

    ARTICLE = ("Catalysis (/kəˈtælɪsɪs/) is the increase in rate of a chemical reaction "
               "due to an added substance known as a catalyst. Catalysts are not consumed "
               "by the reaction and remain unchanged after the reaction. If the reaction "
               "is rapid, a very small amount of catalyst often suffices.")

    def test_verbatim(self):
        s, text, _ = locate_passage("Catalysts are not consumed by the reaction and "
                                    "remain unchanged after the reaction.", self.ARTICLE)
        self.assertEqual(s, "verbatim")
        self.assertTrue(text.startswith("Catalysts are not consumed"))

    def test_located_without_pronunciation(self):
        s, text, _ = locate_passage("Catalysis is the increase in rate of a chemical "
                                    "reaction due to an added substance known as a "
                                    "catalyst.", self.ARTICLE)
        self.assertEqual(s, "located")
        self.assertIn("/kəˈtælɪsɪs/", text)          # the article's own wording is kept

    def test_fuzzy_and_failed(self):
        s, _, score = locate_passage("Catalysis is the increase of the rate of a chemical "
                                     "reaction caused by an added substance called a "
                                     "catalyst.", self.ARTICLE)
        self.assertEqual(s, "fuzzy")
        self.assertGreaterEqual(score, FUZZY_MIN)
        s, _, _ = locate_passage("Enzymes are proteins that fold into shapes.", self.ARTICLE)
        self.assertEqual(s, "failed")

    def test_no_split_inside_parentheses(self):
        text = ("Apoptosis (from Ancient Greek: apoptosis, lit. 'falling off') is a form "
                "of programmed cell death. Biochemical events lead to changes.")
        self.assertEqual(split_sentences(text)[0],
                         "Apoptosis (from Ancient Greek: apoptosis, lit. 'falling off') is a "
                         "form of programmed cell death.")
        s, text2, _ = locate_passage("Apoptosis is a form of programmed cell death.", text)
        self.assertEqual(s, "located")
        self.assertIn("apoptosis", text2.lower())

    def test_nested_parentheses(self):
        article = ("A telomere (/x/; from Ancient Greek (telos) 'end' and (meros) 'part') "
                   "is a region of repetitive nucleotide sequences at the ends of linear "
                   "chromosomes. Telomeres are widespread.")
        s, text, _ = locate_passage("A telomere is a region of repetitive nucleotide "
                                    "sequences at the ends of linear chromosomes.", article)
        self.assertEqual(s, "located")
        self.assertIn("(telos)", text)

    # The Ribosome article, three texts:
    #   CACHED   the copy the cache served on 2026-09-30, from which bio_00007
    #            was drafted (an older revision);
    #   LIVE     the live revision 1374738454 as T1 run 3 printed its lead,
    #            with the first heading on its own line as in the API's plain
    #            text (the "()" is where the pronunciation template was);
    #   REWORDED a synthetic rewording (plural subject, "messenger RNA (mRNA)").
    RIBOSOME_CACHED = (
        "A ribosome (/ˈraɪbəzoʊm, -soʊm/) is a ribonucleoprotein particle found in all "
        "cells, both prokaryotic and eukaryotic, responsible for the synthesis of "
        "proteins.\nA ribosome functions as a molecular machine in the translation of "
        "strands of messenger RNA (mRNA) and production of a protein. A ribosome links "
        "amino acids together in the order specified by the codons of mRNA molecules to "
        "form polypeptide chains.\nA ribosome is made up of a large and a small subunit, "
        "each consisting of one or more ribosomal RNA molecules and many ribosomal "
        "proteins. The ribosomes and associated molecules are also known as the "
        "translational apparatus.")
    RIBOSOME_LIVE = (
        "A ribosome () is a ribonucleoprotein particle found in all cells that "
        "synthesizes proteins by translating genetic information encoded in messenger "
        "RNA (mRNA). During translation, the ribosome decodes successive codons in an "
        "mRNA molecule and, with the aid of transfer RNA (tRNA), links amino acids into "
        "a polypeptide chain. Each ribosome comprises a small and a large subunit, each "
        "composed of one or more ribosomal RNA (rRNA) molecules and many ribosomal "
        "proteins. Ribosomes differ in size, composition and organization among "
        "bacteria, archaea and eukaryotes, but they share a core structure that "
        "reflects a common evolutionary origin. Distinct ribosomes are also found in "
        "eukaryotic mitochondria and, in plants and algae, chloroplasts. Ribosomes are "
        "assembled through ribosome biogenesis, which involves rRNA synthesis and "
        "processing together with the assembly of ribosomal proteins into functional "
        "subunits. First observed by George Emil Palade in 1955, ribosomes have been "
        "the subject of extensive structural and functional research. Their discovery "
        "was recognized by the Nobel Prize in Physiology or Medicine in 1974, while "
        "determination of their atomic structure and mechanism through X-ray "
        "crystallography and cryo-electron microscopy was recognized by the Nobel "
        "Prize in Chemistry in 2009.\n\n\n== Overview ==\nThe sequence of RNA that "
        "encodes the sequence of the amino acids in a protein is transcribed into a "
        "messenger RNA (mRNA) chain.")
    RIBOSOME_REWORDED = (
        "Ribosomes are macromolecular machines, found within all cells, that perform "
        "biological protein synthesis. Ribosomes link amino acids together in the order "
        "specified by the codons of messenger RNA (mRNA) molecules to form polypeptide "
        "chains. The ribosomes and associated molecules are also known as the "
        "translational apparatus.")
    # The locators of the two retired drafts, as they were.
    LOCATOR_BIO_00007 = (
        "A ribosome is a ribonucleoprotein particle found in all cells, both prokaryotic "
        "and eukaryotic, responsible for the synthesis of proteins. A ribosome functions "
        "as a molecular machine in the translation of strands of messenger RNA (mRNA) "
        "and production of a protein.")
    LOCATOR_BIO_00011 = (
        "amino acids together in the order specified by the codons of [...] The "
        "ribosomes and associated molecules are also known as the translational "
        "apparatus.")

    def test_bio_00012_is_in_the_live_article(self):
        spec = next(s for s in read_specs() if s["qid"] == "bio_00012")
        status, text, score = locate_passage(spec["source"]["passage"], self.RIBOSOME_LIVE)
        self.assertIn(status, VERIFIED_STATUSES)
        self.assertEqual(score, 1.0)
        self.assertTrue(techqa.matches_text(spec["gold_answers"], text))
        self.assertTrue(text.startswith("A ribosome () is a ribonucleoprotein particle"))
        self.assertTrue(text.endswith("links amino acids into a polypeptide chain."))

    def test_why_the_two_earlier_drafts_were_retired(self):
        """Both were found in the cached copy and neither in the live article."""
        for locator in (self.LOCATOR_BIO_00007, self.LOCATOR_BIO_00011):
            with self.subTest(locator=locator[:30]):
                self.assertIn(locate_passage(locator, self.RIBOSOME_CACHED)[0],
                              VERIFIED_STATUSES)
                self.assertEqual(locate_passage(locator, self.RIBOSOME_LIVE)[0], "failed")
        self.assertIn(locate_passage(self.LOCATOR_BIO_00011, self.RIBOSOME_REWORDED)[0],
                      VERIFIED_STATUSES)          # robust to rewording, not to a rewrite

    # The two items replaced at the style review (2026-10-01) reuse text that
    # run 2 already found in the live articles.
    LOCATOR_BIO_00005 = ("Apoptosis is a form of programmed cell death that occurs in "
                         "multicellular organisms and in some eukaryotic, single-celled "
                         "microorganisms such as yeast.")
    LOCATOR_MATH_00003 = ("In mathematics, the Fibonacci sequence is a sequence in which each "
                          "element is the sum of the two elements that precede it. Numbers that "
                          "are part of the Fibonacci sequence are known as Fibonacci numbers, "
                          "commonly denoted Fn .")

    def test_style_review_fixes_reuse_pinned_text(self):
        specs = {s["qid"]: s for s in read_specs()}
        self.assertNotIn("bio_00005", specs)
        self.assertNotIn("math_00003", specs)
        self.assertEqual(specs["math_00011"]["source"]["passage"], self.LOCATOR_MATH_00003)
        first = specs["bio_00013"]["source"]["passage"].split(techqa.EXCERPT_SEP)[0]
        self.assertEqual(first, self.LOCATOR_BIO_00005)
        self.assertIn("F_n", specs["math_00011"]["question"])     # rules out Lucas (L_n)

    def test_two_excerpts_with_a_fragment(self):
        """bio_00013's locator on a synthetic article: the fragment is stored as
        its whole sentence, joined to the first by the excerpt separator."""
        spec = next(s for s in read_specs() if s["qid"] == "bio_00013")
        article = ("Apoptosis (from Ancient Greek, lit. 'falling off') is a form of programmed "
                   "cell death that occurs in multicellular organisms and in some eukaryotic, "
                   "single-celled microorganisms such as yeast. Biochemical events lead to "
                   "characteristic cell changes and death. These changes include blebbing, cell "
                   "shrinkage, nuclear fragmentation, chromatin condensation, and DNA "
                   "fragmentation.")
        status, text, _ = locate_passage(spec["source"]["passage"], article)
        self.assertEqual(status, "located")
        self.assertIn(techqa.EXCERPT_SEP + "These changes include blebbing", text)
        self.assertTrue(techqa.matches_text(spec["gold_answers"], text))

    def test_headings_end_sentences(self):
        sentences = split_sentences(self.RIBOSOME_LIVE)
        self.assertFalse(any("==" in s for s in sentences))
        self.assertTrue(sentences[-2].endswith("Nobel Prize in Chemistry in 2009."))
        self.assertTrue(sentences[-1].startswith("The sequence of RNA"))
        lead = article_lead(self.RIBOSOME_LIVE, n=50, max_chars=10_000)
        self.assertTrue(lead.endswith("in 2009."))          # the lead section only
        self.assertNotIn("Overview", lead)

    def test_lead_and_best_window(self):
        lead = article_lead(self.RIBOSOME_REWORDED, n=2)
        self.assertTrue(lead.startswith("Ribosomes are macromolecular machines"))
        self.assertTrue(lead.endswith("polypeptide chains."))
        self.assertTrue(article_lead("Word. " * 600, n=500, max_chars=100).endswith(" ..."))
        window = best_window("Ribosomes link amino acids in the order of the mRNA codons "
                             "to form chains.", self.RIBOSOME_REWORDED)
        self.assertIn("polypeptide chains", window)
        self.assertIsNone(best_window("Enzymes fold into shapes.", self.RIBOSOME_REWORDED))

    def test_title_and_permalink(self):
        self.assertEqual(canonical_url("Stack (abstract data type)"),
                         "https://en.wikipedia.org/wiki/Stack_(abstract_data_type)")
        self.assertEqual(canonical_url("Pascal's triangle"),
                         "https://en.wikipedia.org/wiki/Pascal's_triangle")
        self.assertEqual(title_of("https://en.wikipedia.org/wiki/Brewster%27s_angle"),
                         "Brewster's angle")
        self.assertEqual(title_of("https://en.wikipedia.org/wiki/Lenz's_law"), "Lenz's law")
        self.assertTrue(permalink("Lenz's law", 123).endswith("title=Lenz%27s_law&oldid=123"))


# ---------------------------------------------------------------------------
# --verify-online without the network: a scripted stand-in for the API, a
# recording `sleep` (no real waiting) and a temporary sidecar.
# ---------------------------------------------------------------------------

class _FakeResponse:
    def __init__(self, payload: dict):
        self._body = json.dumps(payload).encode("utf-8")

    def read(self) -> bytes:
        return self._body

    def __enter__(self):
        return self

    def __exit__(self, *exc) -> bool:
        return False


def _api_page(title: str, revid: int, text: str) -> dict:
    return {"batchcomplete": True, "query": {"pages": [
        {"pageid": revid, "ns": 0, "title": title, "extract": text,
         "revisions": [{"revid": revid, "parentid": revid - 1,
                        "timestamp": "2026-09-30T00:00:00Z"}]}]}}


def _http_error(code: int, retry_after: Optional[str] = None) -> HTTPError:
    headers = email.message.Message()
    if retry_after is not None:
        headers["Retry-After"] = retry_after
    reason = {403: "Forbidden", 429: "Too Many Requests",
              503: "Service Unavailable"}.get(code, "Error")
    return HTTPError(API, code, reason, headers, None)


class _FakeWiki:
    """Stands in for en.wikipedia.org/w/api.php.

    `articles` maps a title to its plain text. `script` maps a title to
    outcomes played back one per request (an exception is raised, a dict is
    served as JSON); once they are used up the article is served normally.
    `always` maps a title to an exception raised on every request. Requested
    titles and User-Agents are recorded.
    """

    def __init__(self, articles, script=None, always=None):
        self.articles = dict(articles)
        self.script = {k: list(v) for k, v in (script or {}).items()}
        self.always = dict(always or {})
        self.calls: List[str] = []
        self.agents: List[str] = []

    def __call__(self, req, timeout=None):
        title = parse_qs(urlparse(req.full_url).query)["titles"][0]
        self.calls.append(title)
        self.agents.append(req.get_header("User-agent"))
        if title in self.always:
            raise self.always[title]
        if self.script.get(title):
            out = self.script[title].pop(0)
            if isinstance(out, BaseException):
                raise out
            return _FakeResponse(out)
        if title not in self.articles:
            return _FakeResponse({"query": {"pages": [{"title": title, "missing": True}]}})
        return _FakeResponse(_api_page(title, 1000 + len(self.calls), self.articles[title]))


def _gspec(n: int, title: str) -> dict:
    """A grounded spec whose passage is the first sentence of _article(title)."""
    return {"qid": f"phy_0{9000 + n}", "domain": "physics", "kind": "grounded",
            "question": f"Which rule is number {n}?", "gold_answers": [f"{title} rule"],
            "source": {"kind": "grounded", "title": title, "license": "CC BY-SA 4.0",
                       "url": "https://en.wikipedia.org/wiki/" + title.replace(" ", "_"),
                       "passage": f"The {title} rule states that tests never touch the network.",
                       "accessed": "2026-09-30"}}


def _article(title: str) -> str:
    return (f"The {title} rule states that tests never touch the network. "
            f"It is widely used.")


class TestPoliteFetch(unittest.TestCase):
    """fetch_page: Retry-After, backoff, what is and is not retried."""

    def setUp(self):
        self.waits: List[float] = []
        self.log: List[str] = []

    def fetch(self, wiki, title="Alpha"):
        return fetch_page(title, user_agent(None), opener=wiki,
                          sleep=self.waits.append, log=self.log.append)

    def test_retry_after_is_honoured(self):
        wiki = _FakeWiki({"Alpha": _article("Alpha")},
                         script={"Alpha": [_http_error(429, "17")]})
        page = self.fetch(wiki)
        self.assertEqual(page["title"], "Alpha")
        self.assertEqual(self.waits, [17.0 + RETRY_MARGIN_S])
        self.assertEqual(wiki.calls, ["Alpha", "Alpha"])

    def test_backoff_without_retry_after(self):
        wiki = _FakeWiki({"Alpha": _article("Alpha")},
                         script={"Alpha": [_http_error(429), _http_error(503)]})
        self.fetch(wiki)
        self.assertEqual(self.waits, [BACKOFF_429_S, 2 * BACKOFF_429_S])

    def test_gives_up_after_max_attempts(self):
        wiki = _FakeWiki({}, always={"Alpha": _http_error(429)})
        with self.assertRaises(FetchError):
            self.fetch(wiki)
        self.assertEqual(len(wiki.calls), MAX_ATTEMPTS)
        self.assertEqual(self.waits, [BACKOFF_429_S * 2 ** i for i in range(MAX_ATTEMPTS - 1)])

    def test_long_retry_after_stops_at_once(self):
        wiki = _FakeWiki({}, always={"Alpha": _http_error(429, "3600")})
        with self.assertRaises(FetchError) as ctx:
            self.fetch(wiki)
        self.assertEqual(len(wiki.calls), 1)
        self.assertEqual(self.waits, [])
        self.assertIn("again later", str(ctx.exception))

    def test_forbidden_is_not_retried(self):
        wiki = _FakeWiki({}, always={"Alpha": _http_error(403)})
        with self.assertRaises(FetchError) as ctx:
            self.fetch(wiki)
        self.assertEqual(len(wiki.calls), 1)
        self.assertIn("--contact", str(ctx.exception))

    def test_network_error_and_maxlag_are_retried(self):
        wiki = _FakeWiki({"Alpha": _article("Alpha")},
                         script={"Alpha": [URLError("connection reset"),
                                           {"error": {"code": "maxlag", "info": "lagged"}}]})
        self.fetch(wiki)
        self.assertEqual(self.waits, [BACKOFF_TRANSIENT_S, 2 * BACKOFF_429_S])

    def test_missing_article(self):
        with self.assertRaises(ArticleMissing):
            self.fetch(_FakeWiki({}))

    def test_retry_after_formats(self):
        now = datetime(2026, 9, 30, 12, 0, 0, tzinfo=timezone.utc)
        self.assertEqual(retry_after_seconds("Wed, 30 Sep 2026 12:00:30 GMT", now), 30.0)
        self.assertEqual(retry_after_seconds("25"), 25.0)
        self.assertIsNone(retry_after_seconds(None))
        self.assertIsNone(retry_after_seconds("soon"))

    def test_user_agent_never_invents_a_contact(self):
        ua = user_agent(None)
        self.assertIn("no contact given", ua)
        self.assertNotIn("@", ua)
        self.assertIn("someone@example.org", user_agent("someone@example.org"))
        self.assertIn("https://example.org/triage", user_agent("https://example.org/triage"))
        self.assertIn("User:Example", user_agent("User:Example"))
        with self.assertRaises(ValueError):
            user_agent("call me maybe")


class TestVerifyResume(unittest.TestCase):
    """verify_online: pacing, progress saved after every article, resume."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.path = Path(self.tmp.name) / "t1_wiki_revisions.json"
        self.waits: List[float] = []
        self.log: List[str] = []

    def verify(self, specs, wiki, refetch=False):
        return verify_online(specs, "UA-test", 7.0, refetch=refetch, path=self.path,
                             opener=wiki, sleep=self.waits.append, log=self.log.append)

    def test_run1_incident_is_survived_and_resumed(self):
        """2026-09-30, run 1: 13 articles, then HTTP 429 on every request."""
        titles = [f"Topic {i:02d}" for i in range(1, 15)]
        specs = [_gspec(i, t) for i, t in enumerate(titles, 1)]
        wiki = _FakeWiki({t: _article(t) for t in titles[:13]},
                         always={titles[13]: _http_error(429)})
        entries, stopped = self.verify(specs, wiki)
        self.assertIsNotNone(stopped)                         # a clean stop, no traceback
        self.assertEqual(len(entries), 13)
        self.assertEqual(len(read_sidecar(self.path)), 13)    # already on disk
        self.assertEqual(self.waits[:13], [7.0] * 13)         # paced
        self.assertEqual(self.waits[13:], [BACKOFF_429_S * 2 ** i
                                           for i in range(MAX_ATTEMPTS - 1)])
        wiki2 = _FakeWiki({t: _article(t) for t in titles})
        entries, stopped = self.verify(specs, wiki2)
        self.assertIsNone(stopped)
        self.assertEqual(wiki2.calls, [titles[13]])           # only the missing one
        self.assertEqual(len(entries), 14)
        self.assertTrue(all(e["status"] == "verbatim" for e in entries.values()))

    def test_pacing_and_agent(self):
        specs = [_gspec(i, t) for i, t in enumerate(["Alpha", "Beta", "Gamma"], 1)]
        wiki = _FakeWiki({t: _article(t) for t in ["Alpha", "Beta", "Gamma"]})
        _, stopped = self.verify(specs, wiki)
        self.assertIsNone(stopped)
        self.assertEqual(self.waits, [7.0, 7.0])              # none before the first
        self.assertEqual(set(wiki.agents), {"UA-test"})

    def test_changed_spec_is_refetched(self):
        specs = [_gspec(i, t) for i, t in enumerate(["Alpha", "Beta"], 1)]
        arts = {t: _article(t) for t in ["Alpha", "Beta"]}
        self.verify(specs, _FakeWiki(arts))
        specs[1]["gold_answers"] = ["Beta rule", "rule of Beta"]
        wiki = _FakeWiki(arts)
        entries, _ = self.verify(specs, wiki)
        self.assertEqual(wiki.calls, ["Beta"])
        self.assertEqual(entries[specs[1]["qid"]]["spec_sha"], spec_sha(specs[1]))
        wiki = _FakeWiki(arts)
        self.verify(specs, wiki, refetch=True)
        self.assertEqual(wiki.calls, ["Alpha", "Beta"])

    def test_failed_item_is_refetched_with_its_lead(self):
        """2026-09-30, run 2: a locator the live article no longer contains."""
        spec = _gspec(1, "Alpha")
        moved = "Alpha is now described differently. Its rule was renamed."
        entries, _ = self.verify([spec], _FakeWiki({"Alpha": moved}))
        entry = entries[spec["qid"]]
        self.assertEqual(entry["status"], "failed")
        self.assertIn("not in this revision", entry["note"])
        self.assertTrue(entry["lead"].startswith("Alpha is now described differently."))
        wiki = _FakeWiki({"Alpha": moved})
        self.verify([spec], wiki)
        self.assertEqual(wiki.calls, ["Alpha"])               # failed: fetched again
        wiki = _FakeWiki({"Alpha": _article("Alpha")})
        entries, _ = self.verify([spec], wiki)
        self.assertEqual(entries[spec["qid"]]["status"], "verbatim")
        self.assertNotIn("lead", entries[spec["qid"]])
        wiki = _FakeWiki({"Alpha": _article("Alpha")})
        self.verify([spec], wiki)
        self.assertEqual(wiki.calls, [])                      # verified: kept

    def test_verified_build_takes_the_current_title(self):
        spec = {**_gspec(1, "Mitochondrion"), "question": "Which organelle is meant?"}
        entry = {"status": "verbatim", "title": "Mitochondria", "revision": 7,
                 "retrieved": "2026-09-30", "passage": "The Mitochondrion rule states x."}
        src = build_grounded(spec, entry)["source"]
        self.assertEqual((src["title"], src["url"], src["revision"]),
                         ("Mitochondria", "https://en.wikipedia.org/wiki/Mitochondria", 7))
        src = build_grounded(spec, None)["source"]           # unverified: the spec's own
        self.assertEqual((src["title"], src["revision"]), ("Mitochondrion", None))

    def test_missing_article_is_a_failed_entry(self):
        specs = [_gspec(1, "Nowhere")]
        entries, stopped = self.verify(specs, _FakeWiki({}))
        self.assertIsNone(stopped)
        entry = entries[specs[0]["qid"]]
        self.assertEqual(entry["status"], "failed")
        self.assertIn("no article", entry["note"])

    def test_stale_entries_do_not_count(self):
        spec = _gspec(1, "Alpha")
        self.assertEqual(current_entries([spec], {spec["qid"]: {"spec_sha": "old"}}), {})
        write_sidecar({"b": {"x": 1}, "a": {"y": 2}}, self.path)
        self.assertEqual(list(read_sidecar(self.path)), ["a", "b"])
        self.assertEqual([p.name for p in Path(self.tmp.name).iterdir()],
                         [self.path.name])                    # no .tmp left behind

    def test_l7_with_and_without_sidecar(self):
        self.assertEqual(lock_reproducible(EXPECTED_OFFLINE_SHA256, "s", None, {})[0], "PASS")
        self.assertEqual(lock_reproducible("0" * 64, "s", None, {})[0], "FAIL")
        prev = {_rel(SPECS_PATH): "s", _rel(SIDECAR_PATH): "c", _rel(OUT_JSONL): "o"}
        self.assertEqual(lock_reproducible("o", "s", "c", prev)[0], "PASS")
        self.assertEqual(lock_reproducible("x", "s", "c", prev)[0], "FAIL")
        self.assertEqual(lock_reproducible("o", "s", "d", prev)[0], "n/a")


class TestPilot(unittest.TestCase):
    """The 70 specs build into items that pass every rule (in memory)."""

    @classmethod
    def setUpClass(cls):
        cls.items = build_items(read_specs(), {})
        cls.problems = attach_item_checks(cls.items)

    def test_all_items_pass(self):
        failing = {q: p for q, p in self.problems.items() if p}
        self.assertEqual(failing, {})

    def test_split_rules(self):
        fails, _ = lock_split(self.items)
        self.assertEqual(fails, [])

    def test_reproducible_offline_build(self):
        text = "".join(techqa.dumps(it) + "\n" for it in self.items)
        sha = hashlib.sha256(text.encode("utf-8")).hexdigest()
        self.assertEqual(sha, EXPECTED_OFFLINE_SHA256)


def run_tests() -> int:
    say("=" * 78)
    say("  TRIAGE - Phase T, step T1 - regression tests (--test)")
    say("  " + datetime.now().strftime("%Y-%m-%d %H:%M:%S") + f"   python {sys.version.split()[0]}")
    say("=" * 78)
    suite = unittest.TestSuite()
    loader = unittest.TestLoader()
    for case in (TestDataPyUnchanged, TestTechqaLoader, TestItemRules, TestTemplates,
                 TestSandbox, TestPassageLocator, TestPoliteFetch, TestVerifyResume,
                 TestPilot):
        suite.addTests(loader.loadTestsFromTestCase(case))
    result = unittest.TextTestRunner(verbosity=2, stream=sys.stdout).run(suite)
    say("")
    say(f"  {result.testsRun} tests, {len(result.failures)} failures, "
        f"{len(result.errors)} errors, {len(result.skipped)} skipped")
    for test, reason in result.skipped:
        say(f"    skipped: {test.id().split('.')[-1]} - {reason}")
    return 0 if result.wasSuccessful() else 1


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--test", action="store_true", help="run the regression tests only")
    ap.add_argument("--verify-online", action="store_true",
                    help="pin Wikipedia revisions for grounded items, then build; "
                         "resumes where an earlier run stopped")
    ap.add_argument("--contact", default=None,
                    help="OPTIONAL contact for Wikimedia's User-Agent policy: an email "
                         "address, an http(s) URL, or 'User:Name'. Without it the run "
                         f"waits {DELAY_UNIDENTIFIED_S:g} s between requests (clients with "
                         "no contact get about 10 requests per minute); with it, "
                         f"{DELAY_IDENTIFIED_S:g} s. Nothing is filled in for you.")
    ap.add_argument("--user-agent", default=None,
                    help="a complete User-Agent string; overrides --contact")
    ap.add_argument("--delay", type=float, default=None,
                    help=f"seconds between requests (default {DELAY_UNIDENTIFIED_S:g}, or "
                         f"{DELAY_IDENTIFIED_S:g} with --contact; minimum {MIN_DELAY_S:g})")
    ap.add_argument("--refetch", action="store_true",
                    help="re-verify every grounded item, including those already pinned")
    args = ap.parse_args()
    if args.test:
        sys.exit(run_tests())
    try:
        agent = args.user_agent or user_agent(args.contact)
    except ValueError as exc:
        ap.error(str(exc))
    delay = args.delay if args.delay is not None else (
        DELAY_IDENTIFIED_S if args.contact else DELAY_UNIDENTIFIED_S)
    if delay < MIN_DELAY_S:
        ap.error(f"--delay must be at least {MIN_DELAY_S:g} s")
    try:
        sys.exit(run(verify=args.verify_online, agent=agent, delay=delay,
                     refetch=args.refetch))
    except KeyboardInterrupt:
        print(f"\nInterrupted. Every article verified before the interruption is saved "
              f"in {SIDECAR_PATH}; run the same command again to resume.")
        sys.exit(130)


if __name__ == "__main__":
    main()