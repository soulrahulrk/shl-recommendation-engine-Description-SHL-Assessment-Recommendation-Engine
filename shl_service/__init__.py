"""Portable SHL catalog ranking. The default path has no third-party imports or I/O beyond the JSON file."""

import json
import math
import re
from collections import Counter
from functools import lru_cache
from itertools import pairwise
from pathlib import Path

DATA_DIR = Path(__file__).resolve().parents[1] / "data"
MAX_QUERY = 5000
TEST_TYPES = (
    "Knowledge & Skills",
    "Personality",
    "Simulation",
    "Ability",
    "Cognitive",
    "Behavior",
    "Development",
    "Emotional Intelligence",
)

_STOP = {
    "a",
    "about",
    "across",
    "also",
    "an",
    "and",
    "any",
    "are",
    "as",
    "assess",
    "assessing",
    "assessment",
    "assessments",
    "at",
    "be",
    "both",
    "by",
    "can",
    "candidate",
    "candidates",
    "completed",
    "description",
    "do",
    "effective",
    "effectively",
    "experience",
    "for",
    "from",
    "has",
    "have",
    "hiring",
    "i",
    "in",
    "is",
    "it",
    "job",
    "knowledge",
    "level",
    "looking",
    "me",
    "minutes",
    "mins",
    "my",
    "need",
    "new",
    "of",
    "on",
    "or",
    "our",
    "position",
    "prefer",
    "required",
    "requirements",
    "requiring",
    "role",
    "should",
    "skills",
    "skill",
    "test",
    "tests",
    "that",
    "the",
    "their",
    "they",
    "this",
    "time",
    "to",
    "us",
    "want",
    "we",
    "who",
    "will",
    "with",
    "work",
    "would",
    "years",
    "you",
    "your",
}
_ALIAS = {
    "coo": "executive",
    "ceo": "executive",
    "cfo": "executive",
    "cto": "executive",
    "admin": "administrative",
    "culturally": "culture",
    "advertisements": "advertising",
    "js": "javascript",
    "py": "python",
    "dotnet": ".net",
    "ms": "microsoft",
    "collaborative": "teamwork",
    "collaborate": "teamwork",
    "collaboration": "teamwork",
    "teams": "team",
    "communications": "communication",
    "communicate": "communication",
    "leaders": "leadership",
    "leader": "leadership",
    "behaviour": "behavior",
    "behavioral": "behavior",
    "behavioural": "behavior",
    "developers": "developer",
    "programmer": "developer",
    "programmers": "developer",
    "coding": "programming",
    "numeracy": "numerical",
    "math": "numerical",
    "mathematics": "numerical",
    "reason": "reasoning",
    "managers": "manager",
    "salesperson": "sales",
    "graduates": "graduate",
    "analysts": "analyst",
    "accountant": "accounting",
}
_RELATED = {
    "teamwork": ("team", "communication", "interpersonal"),
    "developer": ("programming", "software"),
    "programming": ("automata",),
    "leadership": ("management", "manager"),
    "analyst": ("numerical", "statistics", "excel", "sql"),
    "data": ("analytics",),
    "service": ("customer",),
    "sales": ("selling", "communication", "interpersonal", "customer"),
    "marketing": ("advertising", "media", "writing"),
    "administrative": ("computer", "typing", "office"),
    "executive": ("personality", "leadership", "management"),
    "consultant": ("communication", "verbal", "reasoning"),
    "finance": ("numerical", "accounting"),
    "recruiter": ("interview", "communication"),
    "engineer": ("technical", "reasoning"),
    "communication": ("verbal", "interpersonal"),
    "reasoning": ("ability",),
}


def _tokens(text):
    words = re.findall(r"\.net\b|[a-z0-9]+(?:\+\+|#)?", text.casefold())
    return [_ALIAS.get(w, w) for w in words if w not in _STOP and not w.isdigit()]


def _duration(raw):
    # Examples include "7 minutes", "minutes = 15 to 35" and "minutes = Untimed".
    values = re.findall(r"\d+", raw or "")
    return max(map(int, values), default=0) or None


def _result(row):
    return {
        "name": row["test_name"],
        "url": row["url"],
        "description": row.get("description") or "",
        "duration": _duration(row.get("duration")),
        "test_type": list(row.get("test_types", [])),
        "remote_support": row.get("remote_testing", "No"),
        "adaptive_support": row.get("adaptive_irt", "No"),
    }


@lru_cache(maxsize=1)
def catalog():
    rows = json.loads((DATA_DIR / "catalog_enriched.json").read_text(encoding="utf-8"))["tests"]
    if not rows:
        raise RuntimeError("The SHL catalog is empty.")
    return tuple(rows)


@lru_cache(maxsize=1)
def _index():
    documents, frequency = [], Counter()
    for row in catalog():
        title = _tokens(row["test_name"])
        types = _tokens(" ".join(row["test_types"]))
        body = Counter(_tokens(row.get("description", "")))
        frequency.update(set(title) | set(types) | body.keys())
        documents.append((row, title, set(types), body))
    idf = {t: math.log(1 + (len(documents) + 1) / (v + 1)) for t, v in frequency.items()}
    return documents, idf


def _rank(query):
    """Weight exact skills above role synonyms and diversify multi-skill shortlists."""
    documents, idf = _index()
    tokens = _tokens(query)
    terms = set(tokens)
    related = {r for t in terms for r in _RELATED.get(t, ())} - terms
    pairs = set(pairwise(tokens))
    scored = []
    for row, title, types, body in documents:
        title_set = set(title)
        overlap = (terms | related) & (title_set | types | body.keys())
        if not overlap:
            continue
        score = 0
        for t in sorted(overlap):
            # Saturate repeated description words so boilerplate cannot dominate.
            value = 1.6 * body[t] / (body[t] + 1.5) + 1.1 * (t in types)
            if t in title_set:
                value += 3.0 + 3.0 / len(title)
            score += idf[t] * value * (1 if t in terms else 0.4)
        score += 5 * len(pairs.intersection(pairwise(title)))
        if title and title_set <= terms:
            score += 4
        scored.append((score, row, title_set & terms))
    scored.sort(key=lambda item: -item[0])
    return scored


def _query_limit(query):
    limits = []
    text = re.sub(r"\bhalf (?:an )?hour\b", "30 minutes", query.casefold())
    text = re.sub(r"\b(?:one|an)\s+hour\b", "60 minutes", text)
    for m in re.finditer(
        r"\b(?:(under|less than|below)\s+)?(\d{1,3}(?:\.\d+)?)[\s-]*(mins?|minutes?|hours?|hrs?)\b",
        text,
    ):
        minutes = float(m[2]) * (60 if m[3].startswith("h") else 1)
        limits.append(math.ceil(minutes) - 1 if m[1] else math.floor(minutes))
    return min(limits, default=None)


def _validate(query, limit, max_duration, remote_only, adaptive_only, test_type):
    if not isinstance(query, str) or len(query) > MAX_QUERY or not any(c.isalpha() for c in query):
        raise ValueError(f"Describe a role or skill in 1â€“{MAX_QUERY} characters.")
    if type(limit) is not int or not 1 <= limit <= 10:
        raise ValueError("limit must be an integer between 1 and 10.")
    if max_duration is not None and (type(max_duration) is not int or not 1 <= max_duration <= 600):
        raise ValueError("max_duration must be an integer between 1 and 600 minutes.")
    if type(remote_only) is not bool or type(adaptive_only) is not bool:
        raise ValueError("Delivery filters must be booleans.")
    if test_type is not None and (
        not isinstance(test_type, str)
        or test_type.casefold() not in {t.casefold() for t in TEST_TYPES}
    ):
        raise ValueError("Unknown test_type. Choose an SHL assessment type.")


def health():
    return {
        "status": "healthy",
        "mode": "catalog",
        "total_assessments": len(catalog()),
        "vector_store_loaded": False,
        "llm_available": False,
    }


def recommend(
    query,
    *,
    limit=10,
    max_duration=None,
    remote_only=False,
    adaptive_only=False,
    test_type=None,
    vector_store=None,
    reranker=None,
    candidate_limit=None,
):
    """Return catalog records only. Optional retrieval and ranking adapters are supplied by the host."""
    _validate(query, limit, max_duration, remote_only, adaptive_only, test_type)
    query = query.strip()
    inferred = _query_limit(query)
    if inferred is not None:
        max_duration = min(inferred, max_duration) if max_duration is not None else inferred

    if hasattr(vector_store, "similarity"):
        similarities = vector_store.similarity(query)
        lexical = {r["url"]: (score, skills) for score, r, skills in _rank(query)}
        peak = max((s for s, _ in lexical.values()), default=1)
        scored = []
        for row in catalog():
            url = row["url"]
            raw, skills = lexical.get(url, (0, set()))
            cosine = similarities[url]
            if raw == 0 and cosine < 0.23:
                continue
            score = 0.70 * raw / peak + 0.30 * cosine
            scored.append((score, row, skills))
        scored.sort(key=lambda s: -s[0])
    elif vector_store is not None:
        # Apply filters before truncation, even if the top semantic matches are ineligible.
        scored = [
            (row["similarity_score"], row, set())
            for row in vector_store.search(query, top_k=len(vector_store.metadata))
        ]
    else:
        scored = _rank(query)
    pool = []
    for score, row, skills in scored:
        if remote_only and row.get("remote_testing") != "Yes":
            continue
        if adaptive_only and row.get("adaptive_irt") != "Yes":
            continue
        if test_type and test_type.casefold() not in {t.casefold() for t in row["test_types"]}:
            continue
        if max_duration is not None:
            minutes = _duration(row.get("duration"))
            if minutes is None or minutes > max_duration:
                continue
        pool.append((score, row, skills))

    candidates, covered = [], set()
    while pool and len(candidates) < (candidate_limit or (20 if reranker else limit)):
        # Prefer a second requested skill over near-duplicate variants of the first one.
        idx = max(
            range(len(pool)),
            key=lambda i: (
                pool[i][0]
                * (
                    (0.70 if vector_store is not None else 0.48)
                    if pool[i][2] and pool[i][2] <= covered
                    else 1
                )
            ),
        )
        _, row, skills = pool.pop(idx)
        candidates.append(row)
        covered.update(skills)

    if candidates and reranker:
        try:
            reranked = reranker.rerank(query, candidates, top_k=limit)["recommendations"]
            order = list(dict.fromkeys(r["url"] for r in reranked))
            by_url = {row["url"]: row for row in candidates}
            candidates = [by_url[u] for u in order if u in by_url] + [
                row for row in candidates if row["url"] not in order
            ]
        except (KeyError, TypeError, ValueError, RuntimeError, OSError):
            # Invalid model output must never replace the original trusted records.
            pass
    return [_result(row) for row in candidates[: candidate_limit or limit]]
