"""
TechQA: polite access to the Wikipedia (MediaWiki) API, and the text
utilities Phase T uses on Wikipedia pages.
=====================================================================

Phase T, step T2 (first version); T3 reuses it. T1's script keeps its own
frozen copy of the fetch code, because old step scripts are not edited.

    from src import techqa_wiki as tw
    client = tw.WikiClient(tw.user_agent(None))           # 7 s between requests
    titles = tw.list_prefix_pages(client, "Vital articles/Level/5/")
    page = tw.page_wikitext(client, titles[0])
    parsed = tw.parse_list_page(page["wikitext"])

Politeness, and why it is built this way
----------------------------------------
Wikimedia's API gateway rate-limits every client. As summarised by two
independent secondary sources in 2026 (the official page,
https://www.mediawiki.org/wiki/Wikimedia_APIs/Rate_limits, could not be
opened from Claude's sandbox):

    User-Agent without contact information ("unidentified")     ~ 10 requests / min
    User-Agent with contact information (email, URL, user page)  ~ 200 requests / min

T1 learned this in practice: run 1 sent one request per second without a
contact and received HTTP 429 at the 14th request. Every request therefore
goes through one `WikiClient`:

  * it waits `delay` seconds between requests (7 s without a contact, 1 s
    with one), and not before the first;
  * HTTP 429 / 503 wait for the server's Retry-After (+1 s), else 10, 20, 40,
    80, 160 s; network errors, cut-off responses and other 5xx wait 5, 10,
    20 ... s; at most six attempts per request; a requested wait above five
    minutes stops the run instead of sleeping;
  * HTTP 403 / 404 and API errors are never retried, except the API's own
    "maxlag" / "ratelimited", which mean "come back later";
  * it never fills in a contact: one is sent only when the person running
    the script passes it.

Callers save their progress after every unit of work, so a stopped run
resumes where it stopped.

Vital Articles list pages
-------------------------
`parse_list_page` reads the wikitext of one list page:

  * section headings `== Physics (1,234 articles) ==` become a path
    ["Physics", ...], with the trailing counts removed;
  * every list line (`#`, `*`, `:`) contributes its FIRST main-namespace
    link, which is the listed article;
  * every table cell (`|` lines, split on `||`) contributes its first
    main-namespace link;
  * links to other namespaces (File:, Category:, Wikipedia: ...) and
    interwiki links are ignored.

It also counts what it could not read: list lines without a link, and lines
outside lists that carry links. A wrong parse is then visible in the report,
not silent.

Full articles (T2b, D13)
------------------------
`page_extract` fetches one article's current revision as plain text
(TextExtracts), with its revision id, following redirects and reporting
disambiguation pages. `clean_article` applies the written rules "clean-1"
(see CLEAN_RULES): non-content sections dropped, template leftovers such as an
empty "()" removed, and sentences with formula markup flagged. The raw text
is always stored next to the cleaned one, so a rule can be audited or
changed later without fetching again.

Sentences
---------
`split_sentences` is T1 v0.5's splitter. It splits only outside parentheses
and brackets, never after a common abbreviation, and a section heading always
ends a sentence.
"""

from __future__ import annotations

import email.utils
import html
import http.client
import json
import re
import sys
import time
from datetime import datetime, timezone
from typing import Callable, Dict, Iterator, List, Optional
from urllib.error import HTTPError, URLError
from urllib.parse import quote, urlencode
from urllib.request import Request, urlopen

# ===========================================================================
# Constants
# ===========================================================================

API = "https://en.wikipedia.org/w/api.php"
WIKI = "https://en.wikipedia.org/wiki/"
UA_CLIENT = "TRIAGE-techqa-bot/1.0"
UA_PURPOSE = "M.Tech thesis research, Phase T"

DELAY_UNIDENTIFIED_S = 7.0     # < 10 requests per minute
DELAY_IDENTIFIED_S = 1.0       # far below 200 requests per minute
MIN_DELAY_S = 0.5
MAX_ATTEMPTS = 6               # requests per call, first try included
BACKOFF_429_S = 10.0           # 429 / 503 / maxlag without Retry-After: 10, 20, 40 ...
BACKOFF_TRANSIENT_S = 5.0      # network errors, other 5xx: 5, 10, 20 ...
RETRY_MARGIN_S = 1.0           # added to the server's Retry-After
MAX_WAIT_S = 300.0             # a longer requested wait stops the run
RETRYABLE_HTTP = frozenset({429, 500, 502, 503, 504})
RETRYABLE_API_ERRORS = frozenset({"maxlag", "ratelimited"})
CONTACT_RE = re.compile(r"^(?:[^@\s]+@[^@\s]+\.[^@\s]+|https?://\S+|User:\S.*)$")

# Namespaces and interwiki prefixes a list-page link can carry. A link whose
# prefix (before the first ":") is one of these is not an article.
NON_ARTICLE_PREFIXES = frozenset({
    "file", "image", "category", "wikipedia", "wp", "project", "template", "help",
    "portal", "talk", "user", "special", "media", "module", "draft", "mediawiki",
    "book", "timedtext", "gadget", "topic", "education program", "wikt", "wiktionary",
    "w", "s", "q", "b", "n", "v", "voy", "c", "commons", "meta", "m", "species",
    "d", "wikidata", "mw", "phab", "en", "simple",
})


# ===========================================================================
# Errors and the User-Agent
# ===========================================================================

class FetchError(RuntimeError):
    """A request could not be completed; the message says why and what to do."""


class ArticleMissing(LookupError):
    """The API answered, and the page does not exist."""


def user_agent(contact: Optional[str] = None) -> str:
    """The User-Agent, in the format Wikimedia's policy asks for:
    'client/version (contact information) library/version'.

    Without a contact the client counts as unidentified: slower, but it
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


# ===========================================================================
# The client
# ===========================================================================

class WikiClient:
    """Every request to the API, paced and retried as described above.

    `opener`, `sleep` and `log` are injectable, so the tests never touch the
    network or the clock. `requests` counts the HTTP requests sent.
    """

    def __init__(self, agent: str, delay: float = DELAY_UNIDENTIFIED_S, *,
                 api: str = API, opener: Optional[Callable] = None,
                 sleep: Optional[Callable[[float], None]] = None,
                 log: Optional[Callable[[str], None]] = None):
        if delay < MIN_DELAY_S:
            raise ValueError(f"delay must be at least {MIN_DELAY_S:g} s")
        self.agent, self.delay, self.api = agent, delay, api
        self._opener = opener or urlopen
        self._sleep = sleep or time.sleep
        self._log = log or print
        self.requests = 0

    def get(self, params: Dict[str, str]) -> dict:
        """One API call: GET, JSON, formatversion 2, `maxlag=5` (API etiquette).

        Returns the decoded JSON object. Raises FetchError when it gives up.
        """
        query = {"format": "json", "formatversion": "2", "maxlag": "5", **params}
        url = f"{self.api}?{urlencode(query)}"
        if self.requests:
            self._sleep(self.delay)                    # pace: one call per `delay`
        last = "no attempt made"
        for attempt in range(1, MAX_ATTEMPTS + 1):
            self.requests += 1
            try:
                req = Request(url, headers={"User-Agent": self.agent,
                                            "Accept": "application/json"})
                with self._opener(req, timeout=60) as resp:
                    retry_hdr = _header(resp, "Retry-After")
                    payload = json.loads(resp.read().decode("utf-8"))
                if not isinstance(payload, dict):
                    raise ValueError("the response is not a JSON object")
                err = payload.get("error")
                if not err:
                    return payload
                code = str(err.get("code", ""))
                if code not in RETRYABLE_API_ERRORS:
                    raise FetchError(f"API error {code!r}: {err.get('info', '')}")
                last = f"API error {code!r}"
                asked = retry_after_seconds(retry_hdr)
                wait = (asked + RETRY_MARGIN_S if asked is not None
                        else BACKOFF_429_S * 2 ** (attempt - 1))
            except FetchError:
                raise
            except HTTPError as exc:                     # before URLError: a subclass
                last = f"HTTP {exc.code} {exc.reason}"
                if exc.code not in RETRYABLE_HTTP:
                    hint = (" - Wikimedia refused this client; see --contact in --help"
                            if exc.code == 403 else "")
                    raise FetchError(f"{last}{hint}") from None
                if exc.code in (429, 503):
                    asked = retry_after_seconds(_header(exc, "Retry-After"))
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
                raise FetchError(f"{last}; Wikipedia asks to wait {wait:.0f} s, so run "
                                 f"the same command again later")
            self._log(f"           {last} - waiting {wait:.0f} s "
                      f"(attempt {attempt} of {MAX_ATTEMPTS})")
            self._sleep(wait)
        raise FetchError(f"gave up after {MAX_ATTEMPTS} attempts ({last})")

    def query_continue(self, params: Dict[str, str]) -> Iterator[dict]:
        """action=query, following the API's `continue` tokens to the end."""
        cont: Dict[str, str] = {}
        while True:
            payload = self.get({"action": "query", **params, **cont})
            yield payload
            if "continue" not in payload:
                return
            cont = {k: str(v) for k, v in payload["continue"].items()}


def _header(obj, name: str) -> Optional[str]:
    """A response header, from a urllib response or an HTTPError; None if absent."""
    headers = getattr(obj, "headers", None)
    try:
        return headers.get(name) if headers is not None else None
    except AttributeError:
        return None


# ===========================================================================
# API helpers
# ===========================================================================

def list_prefix_pages(client: WikiClient, prefix: str, namespace: int = 4) -> List[str]:
    """Titles of every non-redirect page whose title starts with `prefix` in
    `namespace` (4 = the Wikipedia: project namespace), in API order."""
    titles: List[str] = []
    for payload in client.query_continue({
            "list": "allpages", "apnamespace": str(namespace), "apprefix": prefix,
            "apfilterredir": "nonredirects", "aplimit": "max"}):
        titles += [p["title"] for p in payload.get("query", {}).get("allpages", [])]
    return titles


def page_wikitext(client: WikiClient, title: str) -> dict:
    """The current revision of one page: title, page id, revision id,
    timestamp and wikitext (redirects followed)."""
    payload = client.get({"action": "query", "prop": "revisions", "titles": title,
                          "rvprop": "ids|timestamp|content", "rvslots": "main",
                          "redirects": "1"})
    page = payload["query"]["pages"][0]
    if page.get("missing") or page.get("invalid"):
        raise ArticleMissing(f"Wikipedia has no page titled {title!r}")
    rev = page["revisions"][0]
    return {"title": page["title"], "pageid": page.get("pageid"),
            "revision": int(rev["revid"]), "timestamp": rev["timestamp"],
            "wikitext": rev["slots"]["main"]["content"]}


def canonical_url(title: str) -> str:
    """The article URL for a title, in the same style as the T1 spec URLs."""
    return WIKI + quote(title.replace(" ", "_"), safe="()'_,:!")


def permalink(title: str, revision: int) -> str:
    """A link to one exact revision of a page."""
    return (f"https://en.wikipedia.org/w/index.php?title="
            f"{quote(title.replace(' ', '_'))}&oldid={revision}")


# ===========================================================================
# Wikitext of Vital Articles list pages
# ===========================================================================

WIKI_HEADING_RE = re.compile(r"^(={2,6})\s*(.+?)\s*\1\s*$")
WIKI_LINK_RE = re.compile(r"\[\[([^\[\]|]+?)(?:\|[^\[\]]*)?\]\]")
TEMPLATE_RE = re.compile(r"\{\{[^{}]*\}\}")
TRAILING_COUNT_RE = re.compile(r"\s*\([^()]*\d[^()]*\)\s*$")
LIST_MARKERS = ("#", "*", ":")


def normalize_title(raw: str) -> str:
    """'quantum_mechanics#History' -> 'Quantum mechanics' (MediaWiki style:
    no anchor, spaces for underscores, first letter in upper case)."""
    t = html.unescape(raw).split("#", 1)[0].replace("_", " ")
    t = " ".join(t.split())
    return t[:1].upper() + t[1:] if t else t


def is_article_link(target: str) -> bool:
    """True for a link to a main-namespace article."""
    t = target.strip()
    if not t or t.startswith(":") or t.startswith("#"):
        return False
    if ":" in t:
        prefix = t.split(":", 1)[0].strip().lower()
        if prefix in NON_ARTICLE_PREFIXES:
            return False
    return True


def first_article_link(text: str) -> Optional[str]:
    """The first main-namespace link in a piece of wikitext, normalised."""
    for m in WIKI_LINK_RE.finditer(text):
        if is_article_link(m.group(1)):
            title = normalize_title(m.group(1))
            if title:
                return title
    return None


def clean_heading(raw: str) -> str:
    """'[[Physics]] (1,234 articles)' -> 'Physics'. Links are replaced by their
    text, templates and bold/italic quotes are removed, and trailing counts
    such as '(1,234 articles)' or '(150/150)' are dropped."""
    h = TEMPLATE_RE.sub("", raw)
    h = re.sub(r"\[\[([^\[\]|]+?)\|([^\[\]]*)\]\]", r"\2", h)
    h = re.sub(r"\[\[([^\[\]]+?)\]\]", r"\1", h)
    h = h.replace("'''", "").replace("''", "")
    h = html.unescape(h)
    while True:
        stripped = TRAILING_COUNT_RE.sub("", h)
        if stripped == h:
            break
        h = stripped
    return " ".join(h.split()).strip(" :")


def parse_list_page(wikitext: str) -> dict:
    """Sections and listed articles of one Vital Articles list page.

    Returns {"sections": [{"path": [...], "articles": [...]}, ...], "stats": {...}}.
    Sections appear in page order, with only those that list at least one
    article. An article listed twice on the page keeps its first place, and
    the repeat is counted in stats["duplicates"].
    """
    path: List[str] = []
    sections: List[dict] = []
    current: Optional[dict] = None
    seen: set = set()
    stats = {"lines": 0, "list_lines": 0, "list_lines_without_link": 0,
             "table_cells_with_link": 0, "other_lines_with_links": 0,
             "duplicates": 0, "articles": 0}

    def add(title: str) -> None:
        nonlocal current
        if title in seen:
            stats["duplicates"] += 1
            return
        seen.add(title)
        if current is None or current["path"] != path:
            current = {"path": list(path), "articles": []}
            sections.append(current)
        current["articles"].append(title)

    for line in wikitext.splitlines():
        stats["lines"] += 1
        stripped = line.strip()
        m = WIKI_HEADING_RE.match(stripped)
        if m:
            level = len(m.group(1)) - 2              # "==" -> 0, "===" -> 1, ...
            path = path[:level] + [clean_heading(m.group(2))]
            continue
        if stripped.startswith(LIST_MARKERS):
            stats["list_lines"] += 1
            title = first_article_link(stripped)
            if title:
                add(title)
            else:
                stats["list_lines_without_link"] += 1
        elif stripped.startswith("|") and not stripped.startswith(("|-", "|}", "|+")):
            for cell in stripped.lstrip("|").split("||"):
                title = first_article_link(cell)
                if title:
                    stats["table_cells_with_link"] += 1
                    add(title)
        elif first_article_link(stripped):
            stats["other_lines_with_links"] += 1
    stats["articles"] = len(seen)
    return {"sections": sections, "stats": stats}


def sample_list_lines(wikitext: str, k: int = 3, width: int = 100) -> List[str]:
    """The first `k` list lines of a page, shortened: for the report, so that
    a format the parser does not know shows up at once."""
    out = []
    for line in wikitext.splitlines():
        s = line.strip()
        if s.startswith(LIST_MARKERS) or (s.startswith("|") and "[[" in s):
            out.append(s if len(s) <= width else s[:width - 3] + "...")
            if len(out) == k:
                break
    return out


# ===========================================================================
# Sentences (T1 v0.5's splitter)
# ===========================================================================

# A section heading in the API's plain text, on a line of its own:
# "== Overview ==", "=== Structure ===".
HEADING_LINE_RE = re.compile(r"^[ \t]*={2,}[^=\n]+={2,}[ \t]*$", re.M)
# Tokens after which a full stop does not end a sentence.
ABBREVIATIONS = frozenset({"i.e.", "e.g.", "lit.", "pl.", "cf.", "etc.", "approx.",
                           "vs.", "no.", "fig.", "st.", "dr.", "mr.", "mrs.", "c."})


def split_sentences(text: str) -> List[str]:
    """Sentences of an article's plain text, split only OUTSIDE parentheses
    and brackets, and never after a common abbreviation ("lit.", "i.e.").
    A section heading ends a sentence and is dropped."""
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


def slug(title: str) -> str:
    """A file name for a page title that is safe on Windows and Linux:
    'Wikipedia:Vital articles/Level/5/Physical sciences/Physics' ->
    'Vital_articles__Level__5__Physical_sciences__Physics'."""
    t = title.split(":", 1)[1] if title.lower().startswith("wikipedia:") else title
    t = t.replace("/", "__").replace(" ", "_")
    return re.sub(r"[^A-Za-z0-9_.\-]", "-", t)


def utc_today() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%d")


HTML_TAG_RE = re.compile(r"<[^>]*>")


def heading_key(name: str) -> str:
    """How two section names are compared: HTML tags removed (T2a found
    '<span id="Astronomy></span>Astronomical technology'), entities decoded,
    spaces collapsed, case folded."""
    return " ".join(html.unescape(HTML_TAG_RE.sub("", name)).split()).casefold()


# ===========================================================================
# Full articles (T2b, D13)
# ===========================================================================

LIST_LIKE_PREFIXES = ("list of ", "lists of ", "outline of ", "glossary of ",
                      "index of ", "timeline of ", "comparison of ")

# Sections that hold no article prose. A section whose path contains one of
# these names is dropped together with its subsections.
NON_CONTENT_HEADINGS = frozenset({
    "see also", "references", "notes", "further reading", "external links",
    "bibliography", "sources", "citations", "footnotes", "gallery",
    "notes and references", "references and notes", "explanatory notes",
    "works cited", "primary sources", "secondary sources", "literature",
    "publications", "selected publications", "cited sources", "general references",
    "specific references", "endnotes", "general and cited sources",
    "general and cited references", "citations and notes", "notes and citations",
    "sources and further reading", "references and further reading",
})

CLEAN_RULES = "clean-1"
# clean-1, applied to the API's plain text; the raw text is always kept:
#   C1  drop non-content sections (NON_CONTENT_HEADINGS) with their subsections;
#   C2  remove empty or punctuation-only parentheses that follow a space,
#       left where a template was removed: "A ribosome () is" -> "A ribosome is".
#       A parenthesis glued to a word is kept, so "print()" stays intact;
#   C3  no-break spaces become spaces; whitespace is collapsed by the
#       sentence splitter;
#   C4  sentences that carry formula markup ("{\displaystyle") are kept but
#       flagged, because their text is not readable prose.
EMPTY_PAREN_RE = re.compile(r"[ \t]+\(\s*[;,.:–\-]*\s*\)")
FORMULA_MARK = "{\\displaystyle"
PLAIN_HEADING_RE = re.compile(r"^[ \t]*(={2,6})[ \t]*(.+?)[ \t]*\1[ \t]*$")


def list_like_title(title: str) -> bool:
    """'List of ...', 'Outline of ...' and the like: pages of links, not prose."""
    return title.casefold().startswith(LIST_LIKE_PREFIXES)


def page_extract(client: WikiClient, title: str) -> dict:
    """The current revision of one article as plain text (TextExtracts), with
    its section headings as '== Heading ==' lines.

    Returns {"status": ...} with status 'ok', 'missing', 'disambiguation' or
    'empty'; every status except 'missing' also carries title, pageid,
    revision, timestamp and text. Redirects are followed and recorded.
    """
    payload = client.get({"action": "query", "prop": "extracts|revisions|pageprops",
                          "titles": title, "explaintext": "1", "exsectionformat": "wiki",
                          "rvprop": "ids|timestamp", "ppprop": "disambiguation",
                          "redirects": "1"})
    query = payload["query"]
    page = query["pages"][0]
    if page.get("missing") or page.get("invalid"):
        return {"status": "missing", "title": title}
    rev = page["revisions"][0]
    text = page.get("extract") or ""
    redirect = next((r.get("from") for r in query.get("redirects", []) or []), None)
    out = {"title": page["title"], "pageid": page.get("pageid"),
           "revision": int(rev["revid"]), "timestamp": rev["timestamp"],
           "redirected_from": redirect, "text": text}
    if "disambiguation" in (page.get("pageprops") or {}):
        out["status"] = "disambiguation"
    elif not text.strip():
        out["status"] = "empty"
    else:
        out["status"] = "ok"
    return out


def split_plain_sections(text: str) -> List[tuple]:
    """[(heading path, body text), ...] of an article's plain text; the lead
    has the path []. Sections with an empty body are left out."""
    out, path, buf = [], [], []
    for line in text.splitlines():
        m = PLAIN_HEADING_RE.match(line)
        if m:
            out.append((list(path), "\n".join(buf)))
            level = len(m.group(1)) - 2
            path = path[:level] + [m.group(2).strip()]
            buf = []
        else:
            buf.append(line)
    out.append((list(path), "\n".join(buf)))
    return [(p, b) for p, b in out if b.strip()]


def clean_article(text: str) -> dict:
    """Rules clean-1 on one article's plain text (see CLEAN_RULES above).

    Returns {"rules": "clean-1", "sections": [{"path", "sentences",
    "formula"}], "stats": {"sentences", "formula_sentences",
    "text_sentences"}}, where "formula" lists the indices of flagged sentences.
    """
    sections = []
    n_sent = n_formula = 0
    for path, body in split_plain_sections(text):
        if any(p.strip().casefold() in NON_CONTENT_HEADINGS for p in path):
            continue
        body = EMPTY_PAREN_RE.sub("", body.replace(" ", " "))
        sentences = split_sentences(body)
        if not sentences:
            continue
        formula = [i for i, s in enumerate(sentences) if FORMULA_MARK in s]
        sections.append({"path": path, "sentences": sentences, "formula": formula})
        n_sent += len(sentences)
        n_formula += len(formula)
    return {"rules": CLEAN_RULES, "sections": sections,
            "stats": {"sentences": n_sent, "formula_sentences": n_formula,
                      "text_sentences": n_sent - n_formula}}


__all__ = [
    "API", "WIKI", "UA_CLIENT", "DELAY_UNIDENTIFIED_S", "DELAY_IDENTIFIED_S",
    "MIN_DELAY_S", "MAX_ATTEMPTS", "BACKOFF_429_S", "BACKOFF_TRANSIENT_S",
    "RETRY_MARGIN_S", "MAX_WAIT_S", "FetchError", "ArticleMissing", "user_agent",
    "retry_after_seconds", "WikiClient", "list_prefix_pages", "page_wikitext",
    "canonical_url", "permalink", "normalize_title", "is_article_link",
    "first_article_link", "clean_heading", "parse_list_page", "sample_list_lines",
    "split_sentences", "slug", "utc_today", "heading_key", "LIST_LIKE_PREFIXES",
    "NON_CONTENT_HEADINGS", "CLEAN_RULES", "list_like_title", "page_extract",
    "split_plain_sections", "clean_article",
]