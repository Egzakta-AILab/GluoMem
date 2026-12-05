"""Graduated Stage-1 SkyDiscover AdaEvolve retrieval, date-anchoring, and packing engine.

Combines:
  1. Deterministic EN + SR (Latin & Cyrillic) relative-date anchoring against session dates.
  2. Lightweight Unicode proper-noun/identifier extraction (zero LLM).
  3. Query-intent classification (temporal, preference, historical, explicit date).
  4. Fast word BM25 + character 4-gram BM25 over date-anchored text.
  5. Evolved multi-lane fusion (`select_passages`):
     - Budget- & temporal-adaptive semantic/lexical/char weighting
     - User-authorship lift for preference/persona queries
     - Radius-2 asymmetric same-session context spread
     - Peak-gated IDF 1-hop cross-session entity bridging
     - Median-size-conditioned long-turn density normalization
     - Delayed soft session-diversity decay (`count >= 2 -> * 0.95`)
"""

from __future__ import annotations

import calendar
import math
import re
from collections import Counter, defaultdict
from dataclasses import dataclass
from datetime import date, timedelta
from typing import TYPE_CHECKING

import numpy as np

from gluomem.search.multilingual import cyrillic_to_latin

if TYPE_CHECKING:
    from collections.abc import Sequence

_WORD_RE = re.compile(r"[^\W_]+", re.UNICODE)
_DATE_PREFIX_RE = re.compile(r"^\[(\d{4}-\d{2}-\d{2})\]")
_STOP = frozenset(
    {
        "a",
        "an",
        "and",
        "are",
        "as",
        "at",
        "be",
        "been",
        "by",
        "did",
        "do",
        "does",
        "for",
        "from",
        "had",
        "has",
        "have",
        "he",
        "her",
        "his",
        "how",
        "i",
        "in",
        "is",
        "it",
        "its",
        "me",
        "my",
        "of",
        "on",
        "or",
        "our",
        "she",
        "so",
        "that",
        "the",
        "their",
        "them",
        "they",
        "this",
        "to",
        "was",
        "we",
        "were",
        "what",
        "when",
        "where",
        "which",
        "who",
        "why",
        "will",
        "with",
        "would",
        "you",
        "your",
    }
)

_WEEKDAYS = {
    "monday": 0,
    "mon": 0,
    "ponedeljak": 0,
    "ponedeljka": 0,
    "понедељак": 0,
    "tuesday": 1,
    "tue": 1,
    "utorak": 1,
    "utorka": 1,
    "уторак": 1,
    "wednesday": 2,
    "wed": 2,
    "sreda": 2,
    "среда": 2,
    "srede": 2,
    "thursday": 3,
    "thu": 3,
    "cetvrtak": 3,
    "četvrtak": 3,
    "četvrtka": 3,
    "cetvrtka": 3,
    "четвртак": 3,
    "friday": 4,
    "fri": 4,
    "petak": 4,
    "petka": 4,
    "петак": 4,
    "saturday": 5,
    "sat": 5,
    "subota": 5,
    "subote": 5,
    "субота": 5,
    "sunday": 6,
    "sun": 6,
    "nedelja": 6,
    "недеља": 6,
}

_NUM_WORDS = {
    "a": 1,
    "an": 1,
    "one": 1,
    "two": 2,
    "three": 3,
    "four": 4,
    "five": 5,
    "six": 6,
    "seven": 7,
    "eight": 8,
    "nine": 9,
    "ten": 10,
    "couple": 2,
    "jedan": 1,
    "dva": 2,
    "tri": 3,
    "cetiri": 4,
    "četiri": 4,
    "pet": 5,
}

_REL_OFFSET_RE = re.compile(
    r"\b(in\s+)?(\d+|a|an|one|two|three|four|five|six|seven|eight|nine|ten|couple\s+of)\s+"
    r"(day|days|week|weeks|month|months|year|years)\s*(ago|later|from\s+now|before|after)?\b",
    re.IGNORECASE,
)
_LAST_NEXT_UNIT_RE = re.compile(
    r"\b(last|next|this|past|upcoming|prošl\w*|prosl\w*|naredn\w*|sledeć\w*|sledec\w*)\s+"
    r"(monday|tuesday|wednesday|thursday|friday|saturday|sunday|week|month|year|"
    r"weekend|nedelj\w*|mesec\w*|godin\w*|petak|petka|ponedeljak|ponedeljka|utorak|utorka|"
    r"sred\w*|[čc]etvrtak|[čc]etvrtka|subot\w*)\b",
    re.IGNORECASE,
)
_EXPLICIT_DATE_RE = re.compile(
    r"\b(?:\d{4}-\d{2}-\d{2}|"
    r"(?:jan(?:uary)?|feb(?:ruary)?|mar(?:ch)?|apr(?:il)?|may|jun(?:e)?|jul(?:y)?|"
    r"aug(?:ust)?|sep(?:t(?:ember)?)?|oct(?:ober)?|nov(?:ember)?|dec(?:ember)?)\s+\d{1,2}"
    r"(?:(?:st|nd|rd|th)?,?\s*\d{4})?|"
    r"\d{1,2}\s+(?:jan(?:uary)?|feb(?:ruary)?|mar(?:ch)?|apr(?:il)?|may|jun(?:e)?|jul(?:y)?|"
    r"aug(?:ust)?|sep(?:t(?:ember)?)?|oct(?:ober)?|nov(?:ember)?|dec(?:ember)?)(?:\s+\d{4})?)\b",
    re.IGNORECASE,
)
_TEMPORAL_QUERY_RE = re.compile(
    r"\b(when|what\s+date|what\s+day|what\s+year|what\s+month|how\s+long\s+ago|"
    r"before|after|since|until|during|first\s+time|last\s+time|kad|kada|datum|godine)\b",
    re.IGNORECASE,
)
_PREF_QUERY_RE = re.compile(
    r"\b(prefer|favorite|favourite|recommend|suggest|like\s+to|love\s+to|hate|"
    r"allergic|diet|style|habit|routine|avoid|enjoy|usually|typically|gift|present|"
    r"volim|preferiram|preporuč|preporuc)\b",
    re.IGNORECASE,
)
_HISTORY_QUERY_RE = re.compile(
    r"\b(previously|previous|prior|earlier|originally|used\s+to|former|old\s+|"
    r"before\s+the\s+change|superseded|pre-edit|ranije|prethodn|nekada|bivš)\b",
    re.IGNORECASE,
)
_ENTITY_RE = re.compile(
    r"\b(?:[A-ZČĆŽŠĐА-ЯЉЊЋЂЏ][a-zčćžšđа-яљњћђџ]{1,24}"
    r"(?:\s+[A-ZČĆŽŠĐА-ЯЉЊЋЂЏ][a-zčćžšđа-яљњћђџ]{1,24}){0,2}"
    r"|[A-Z]{2,}[0-9-]{1,10}|[A-Za-z]+-\d+)\b"
)
_COMMON_CAPS = frozenset(
    {
        "The",
        "This",
        "That",
        "These",
        "Those",
        "What",
        "When",
        "Where",
        "Which",
        "Who",
        "Why",
        "How",
        "Did",
        "Does",
        "Was",
        "Were",
        "Have",
        "Has",
        "Had",
        "Can",
        "Could",
        "Would",
        "Should",
        "Will",
        "Yes",
        "No",
        "Yeah",
        "Hey",
        "Hi",
        "Hello",
        "Thanks",
        "Thank",
        "Please",
        "Sorry",
        "Sure",
        "Okay",
        "Well",
        "Just",
        "Also",
        "Actually",
        "Really",
        "Very",
        "Maybe",
        "Perhaps",
        "However",
        "Although",
        "Because",
        "Since",
        "After",
        "Before",
        "During",
        "While",
        "Monday",
        "Tuesday",
        "Wednesday",
        "Thursday",
        "Friday",
        "Saturday",
        "Sunday",
        "January",
        "February",
        "March",
        "April",
        "May",
        "June",
        "July",
        "August",
        "September",
        "October",
        "November",
        "December",
    }
)


def _add_months(d: date, delta: int) -> date:
    m = d.month - 1 + delta
    y = d.year + m // 12
    m = m % 12 + 1
    day = min(d.day, calendar.monthrange(y, m)[1])
    return date(y, m, day)


def parse_anchor_date(text: str) -> date | None:
    """Extract leading ``[YYYY-MM-DD]`` session date prefix when present."""
    m = _DATE_PREFIX_RE.match(text)
    if not m:
        return None
    try:
        return date.fromisoformat(m.group(1))
    except ValueError:
        return None


def extract_resolved_dates(text: str, anchor: date | None) -> tuple[str, ...]:
    """Deterministically resolve relative EN/SR temporal phrases against ``anchor``."""
    if anchor is None:
        return ()
    low = cyrillic_to_latin(text).casefold()
    out: list[str] = []

    def add(d: date) -> None:
        iso = d.isoformat()
        if iso not in out:
            out.append(iso)
            out.append(d.strftime("%B %Y"))
            out.append(d.strftime("%B %d, %Y"))

    if "day after tomorrow" in low or "prekosutra" in low:
        add(anchor + timedelta(days=2))
    elif "tomorrow" in low or "sutra" in low or "сутра" in low:
        add(anchor + timedelta(days=1))

    if "day before yesterday" in low or "prekjuce" in low or "prekjuče" in low:
        add(anchor - timedelta(days=2))
    elif "yesterday" in low or "juce" in low or "juče" in low or "јуче" in low:
        add(anchor - timedelta(days=1))

    for m in _REL_OFFSET_RE.finditer(low):
        in_kw, raw_num, unit, direction = m.groups()
        num_key = raw_num.replace(" of", "").strip()
        val = int(num_key) if num_key.isdigit() else _NUM_WORDS.get(num_key, 0)
        if val <= 0 or val > 50:
            continue
        if direction in {"ago", "before"}:
            sign = -1
        elif in_kw or direction in {"later", "from now", "after"}:
            sign = 1
        else:
            continue
        if unit.startswith("day"):
            add(anchor + timedelta(days=sign * val))
        elif unit.startswith("week"):
            add(anchor + timedelta(days=sign * 7 * val))
        elif unit.startswith("month"):
            add(_add_months(anchor, sign * val))
        elif unit.startswith("year"):
            add(_add_months(anchor, sign * 12 * val))

    for m in _LAST_NEXT_UNIT_RE.finditer(low):
        mod, unit = m.group(1), m.group(2)
        is_past = mod.startswith(("last", "past", "prošl", "prosl"))
        is_future = mod.startswith(("next", "upcoming", "naredn", "slede"))
        if not (is_past or is_future):
            continue
        sign = -1 if is_past else 1
        if unit in _WEEKDAYS:
            target_wd = _WEEKDAYS[unit]
            diff = (target_wd - anchor.weekday()) % 7
            delta = -(7 if diff == 0 else (7 - diff)) if sign < 0 else (7 if diff == 0 else diff)
            add(anchor + timedelta(days=delta))
        elif unit.startswith(("week", "nedelj")):
            add(anchor + timedelta(days=sign * 7))
        elif unit.startswith(("month", "mesec")):
            add(_add_months(anchor, sign))
        elif unit.startswith(("year", "godin")):
            add(_add_months(anchor, sign * 12))

    return tuple(dict.fromkeys(out))


def build_dated_index_text(text: str, anchor: date | None = None) -> str:
    """Append non-mutating resolved calendar tokens for lexical/char indexing."""
    eff_anchor = anchor if anchor is not None else parse_anchor_date(text)
    resolved = extract_resolved_dates(text, eff_anchor)
    if not resolved:
        return text
    return f"{text} {' '.join(resolved)}"


def extract_entities(text: str) -> frozenset[str]:
    """Extract lightweight proper-noun / identifier entities without an LLM."""
    ents: set[str] = set()
    for m in _ENTITY_RE.finditer(text):
        tok = m.group(0).strip()
        if tok in _COMMON_CAPS or len(tok) < 2:
            continue
        folded = cyrillic_to_latin(tok).casefold()
        ents.add(tok.casefold())
        if folded != tok.casefold():
            ents.add(folded)
    return frozenset(ents)


@dataclass(frozen=True, slots=True)
class QueryIntent:
    is_temporal: bool
    is_preference: bool
    is_historical: bool
    has_explicit_date: bool
    entities: frozenset[str]


def parse_query_intent(query: str) -> QueryIntent:
    normalized = cyrillic_to_latin(query)
    return QueryIntent(
        is_temporal=bool(_TEMPORAL_QUERY_RE.search(normalized))
        or bool(_EXPLICIT_DATE_RE.search(query)),
        is_preference=bool(_PREF_QUERY_RE.search(normalized)),
        is_historical=bool(_HISTORY_QUERY_RE.search(normalized)),
        has_explicit_date=bool(_EXPLICIT_DATE_RE.search(query)),
        entities=extract_entities(query),
    )


def score_word_bm25(
    query: str, docs: Sequence[str], *, k1: float = 1.5, b: float = 0.75
) -> np.ndarray:
    """Normalized [0, 1] word BM25 scores over ``docs``."""
    n = len(docs)
    if n == 0:
        return np.zeros(0, dtype=np.float64)
    raw = set(_WORD_RE.findall(query.casefold()))
    q_terms = raw - _STOP or raw
    if not q_terms:
        return np.zeros(n, dtype=np.float64)
    lengths = np.zeros(n, dtype=np.float64)
    postings: dict[str, list[tuple[int, int]]] = defaultdict(list)
    for idx, doc in enumerate(docs):
        toks = _WORD_RE.findall(doc.casefold())
        lengths[idx] = len(toks)
        counts = Counter(toks)
        for term in q_terms & counts.keys():
            postings[term].append((idx, counts[term]))
    avgdl = float(lengths.mean()) or 1.0
    scores = np.zeros(n, dtype=np.float64)
    for plist in postings.values():
        df = len(plist)
        idf = math.log(1.0 + (n - df + 0.5) / (df + 0.5))
        for idx, tf in plist:
            denom = tf + k1 * (1.0 - b + b * (lengths[idx] / avgdl))
            scores[idx] += idf * (tf * (k1 + 1.0)) / denom
    mx = float(scores.max())
    return scores / mx if mx > 0.0 else scores


def _char_grams(text: str) -> list[str]:
    cleaned = " ".join(_WORD_RE.findall(text.casefold()))
    if len(cleaned) < 4:
        return [cleaned] if cleaned else []
    return [cleaned[i : i + 4] for i in range(len(cleaned) - 3)]


def score_char_bm25(
    query: str, docs: Sequence[str], *, k1: float = 1.5, b: float = 0.75
) -> np.ndarray:
    """Normalized [0, 1] character 4-gram BM25 scores (morphology & exact IDs)."""
    n = len(docs)
    if n == 0:
        return np.zeros(0, dtype=np.float64)
    q_grams = set(_char_grams(query))
    if not q_grams:
        return np.zeros(n, dtype=np.float64)
    lengths = np.zeros(n, dtype=np.float64)
    postings: dict[str, list[tuple[int, int]]] = defaultdict(list)
    for idx, doc in enumerate(docs):
        grams = _char_grams(doc)
        lengths[idx] = len(grams)
        counts = Counter(grams)
        for g in q_grams & counts.keys():
            postings[g].append((idx, counts[g]))
    avgdl = float(lengths.mean()) or 1.0
    scores = np.zeros(n, dtype=np.float64)
    for plist in postings.values():
        df = len(plist)
        idf = math.log(1.0 + (n - df + 0.5) / (df + 0.5))
        for idx, tf in plist:
            denom = tf + k1 * (1.0 - b + b * (lengths[idx] / avgdl))
            scores[idx] += idf * (tf * (k1 + 1.0)) / denom
    mx = float(scores.max())
    return scores / mx if mx > 0.0 else scores


def select_passages_evolved(
    *,
    intent: QueryIntent,
    lex_dated: np.ndarray,
    char_s: np.ndarray,
    sem: np.ndarray,
    sizes: Sequence[int] | np.ndarray,
    unit_entities: Sequence[frozenset[str]] | None,
    session_keys: Sequence[str | None],
    is_user: Sequence[bool] | np.ndarray,
    budget: int,
) -> list[int]:
    """Graduated Stage-1 AdaEvolve selector returning sorted unit indices <= ``budget``."""
    n = len(sizes)
    if n == 0 or budget <= 0:
        return []

    s_sem = np.maximum(0.0, np.asarray(sem, dtype=np.float64))
    s_lex = np.maximum(0.0, np.asarray(lex_dated, dtype=np.float64))
    s_char = np.maximum(0.0, np.asarray(char_s, dtype=np.float64))
    size_arr = np.asarray(sizes, dtype=np.float64)
    median_size = float(np.median(size_arr))

    has_sem = bool(s_sem.max() > 0.0)
    if has_sem:
        w = 0.90 if budget <= 2048 else 0.65
        if intent.is_temporal:
            w = max(0.35, w - 0.30)
        scores = w * s_sem + (1.0 - w) * (0.72 * s_lex + 0.28 * s_char)
    else:
        scores = 0.72 * s_lex + 0.28 * s_char

    user_mask = np.asarray(is_user, dtype=bool)
    has_user = bool(user_mask.any())
    if has_user and (intent.is_preference or median_size >= 100.0):
        scores = scores * np.where(user_mask, 1.30, 1.0)

    if n > 1:
        same = np.array(
            [
                session_keys[i] is not None and session_keys[i] == session_keys[i + 1]
                for i in range(n - 1)
            ],
            dtype=bool,
        )
        adj = scores.copy()
        if has_user:
            adj[1:] += 0.43 * scores[:-1] * same
            adj[:-1] += 0.37 * scores[1:] * same
        else:
            adj[1:] += 0.40 * scores[:-1] * same
            adj[:-1] += 0.40 * scores[1:] * same
        if n > 2:
            same2 = same[:-1] & same[1:]
            adj[2:] += 0.06 * scores[:-2] * same2
            adj[:-2] += 0.06 * scores[2:] * same2
    else:
        adj = scores.copy()

    # Peak-gated IDF 1-hop cross-session entity bridging
    peak = float(np.max(scores))
    if peak > 0.0 and unit_entities is not None and len(unit_entities) == n:
        k = min(12, n)
        anchors = np.argpartition(-scores, k - 1)[:k]
        anchor_entities: dict[str, list[int]] = {}
        for idx in anchors:
            i = int(idx)
            if scores[i] < 0.55 * peak or not unit_entities[i]:
                continue
            for entity in unit_entities[i]:
                anchor_entities.setdefault(entity, []).append(i)

        if anchor_entities:
            counts: Counter[str] = Counter()
            matches: list[tuple[int, set[str]]] = []
            for i in range(n):
                if not unit_entities[i]:
                    continue
                found = set(unit_entities[i]).intersection(anchor_entities)
                if found:
                    matches.append((i, found))
                    for entity in found:
                        counts[entity] += 1

            for i, found in matches:
                if scores[i] < 0.15 * peak:
                    continue
                gain = 0.0
                for entity in found:
                    count = counts[entity]
                    if count > 16:
                        continue
                    for j in anchor_entities[entity]:
                        if session_keys[i] != session_keys[j]:
                            gain = max(gain, float(scores[j]) / math.sqrt(max(1, count)))
                adj[i] += 0.16 * gain

    if budget > 2048:
        ratio = np.maximum(1.0, size_arr / 360.0)
        adj = adj / np.power(ratio, 0.25)
    elif median_size > 100.0:
        ratio = np.maximum(1.0, size_arr / 500.0)
        adj = adj / np.power(ratio, 0.15)

    pool_size = min(n, 150)
    if n > pool_size:
        pool = np.argpartition(-adj, pool_size - 1)[:pool_size]
        order = pool[np.argsort(-adj[pool], kind="stable")]
    else:
        order = np.argsort(-adj, kind="stable")

    chosen: list[int] = []
    rem = int(budget)

    if not has_user and not intent.is_temporal and median_size < 100.0:
        values = adj[order].copy()
        pool_sizes = size_arr[order]
        pool_sessions = [session_keys[int(i)] for i in order]
        session_counts: dict[str, int] = {}
        while True:
            eligible = (pool_sizes >= 0) & (pool_sizes <= rem) & (values > 0.0)
            if not eligible.any():
                break
            pos = int(np.argmax(np.where(eligible, values, -1.0)))
            i = int(order[pos])
            chosen.append(i)
            rem -= int(size_arr[i])
            values[pos] = -1.0
            key = pool_sessions[pos]
            if key is not None:
                count = session_counts.get(key, 0) + 1
                session_counts[key] = count
                if count >= 2:
                    for j in range(len(order)):
                        if values[j] > 0.0 and pool_sessions[j] == key:
                            values[j] *= 0.95
    else:
        for idx in order:
            i = int(idx)
            if adj[i] <= 0.0:
                break
            sz = int(size_arr[i])
            if 0 <= sz <= rem:
                chosen.append(i)
                rem -= sz

    chosen.sort()
    return chosen
