"""Persistent Top-10 Trending Searches Queue for the Indian Constitution Assistant."""

import json
import os
import random
import time
from typing import Dict, List

TRENDING_FILE = os.path.join("output", "trending_searches.json")
QUEUE_SIZE = 10

DEFAULT_QUERIES: List[str] = [
    "What is Article 21 of the Indian Constitution?",
    "Explain Fundamental Rights in Part III",
    "What does the Preamble of India state?",
    "Right to Equality under Article 14",
    "Directive Principles of State Policy",
    "Right to Constitutional Remedies Article 32",
    "Emergency provisions under Article 352",
    "How is the President of India elected?",
    "42nd Amendment Act overview",
    "Fundamental Duties under Article 51A",
]


def _default_entries() -> List[Dict]:
    """Build an initial 10-item queue from DEFAULT_QUERIES in randomized order."""
    shuffled = list(DEFAULT_QUERIES)
    random.shuffle(shuffled)
    now = time.time()
    return [
        {"query": q, "count": 1, "last_searched": now - idx}
        for idx, q in enumerate(shuffled[:QUEUE_SIZE])
    ]


def _load_entries() -> List[Dict]:
    """Load trending entries from disk, guaranteeing exactly QUEUE_SIZE (10) items."""
    if os.path.exists(TRENDING_FILE):
        try:
            with open(TRENDING_FILE, "r", encoding="utf-8") as f:
                data = json.load(f)
            if isinstance(data, list) and len(data) == QUEUE_SIZE:
                return data
        except (json.JSONDecodeError, OSError):
            pass
    entries = _default_entries()
    _save_entries(entries)
    return entries


def _save_entries(entries: List[Dict]) -> None:
    """Persist exactly QUEUE_SIZE (10) trending entries to disk."""
    os.makedirs(os.path.dirname(TRENDING_FILE), exist_ok=True)
    with open(TRENDING_FILE, "w", encoding="utf-8") as f:
        json.dump(entries[:QUEUE_SIZE], f, indent=2, ensure_ascii=False)


def get_trending_queries() -> List[str]:
    """Return the exact top-10 trending search query strings."""
    entries = _load_entries()
    return [item["query"] for item in entries[:QUEUE_SIZE]]


def record_search(query: str) -> List[str]:
    """Update the top-10 trending queue with a user search, keeping exactly 10 items."""
    cleaned = " ".join(query.strip().split())
    if not cleaned:
        return get_trending_queries()

    entries = _load_entries()
    now = time.time()
    lower_q = cleaned.lower()

    matched = False
    for item in entries:
        if item["query"].lower() == lower_q:
            item["count"] = int(item.get("count", 1)) + 1
            item["last_searched"] = now
            matched = True
            break

    if not matched:
        entries.append({"query": cleaned, "count": 1, "last_searched": now})

    # Sort by highest search count, then most recently searched
    entries.sort(key=lambda x: (int(x.get("count", 1)), float(x.get("last_searched", 0.0))), reverse=True)

    # Maintain exact queue size of 10 (never more, never less)
    entries = entries[:QUEUE_SIZE]
    while len(entries) < QUEUE_SIZE:
        for fallback in DEFAULT_QUERIES:
            if all(e["query"].lower() != fallback.lower() for e in entries):
                entries.append({"query": fallback, "count": 1, "last_searched": 0.0})
                if len(entries) == QUEUE_SIZE:
                    break

    _save_entries(entries)
    return [item["query"] for item in entries]
