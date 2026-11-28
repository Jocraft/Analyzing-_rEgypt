"""Privacy helpers: keep usernames out of every committed word-level table.

At ingestion we store (locally, data/cache/username_lc_hashes.txt) the salted SHA-256 hashes of every
lower-cased author name and every `u/name` mention found in the raw dumps. Before any table that lists
individual words is written to results/, words whose salted hash matches a username are removed.
"""
from __future__ import annotations

import hashlib
from functools import lru_cache

import pandas as pd

from .paths import CACHE

HASH_FILE = CACHE / "username_lc_hashes.txt"


def salted(word: str, salt: str) -> str:
    return hashlib.sha256((salt + word.lower()).encode()).hexdigest()[:16]


@lru_cache(maxsize=1)
def _load() -> tuple[str, frozenset]:
    salt = (CACHE / "author_salt.txt").read_text(encoding="utf-8").strip()
    hashes = frozenset(HASH_FILE.read_text(encoding="utf-8").split()) if HASH_FILE.exists() else frozenset()
    if not hashes:
        raise RuntimeError("username hash list missing: run `python -m src.ingest` first")
    return salt, hashes


def is_username(word: str) -> bool:
    salt, hashes = _load()
    return salted(word, salt) in hashes


def drop_usernames(df: pd.DataFrame, col: str = "word") -> pd.DataFrame:
    keep = ~df[col].astype(str).map(is_username)
    return df[keep].copy()
