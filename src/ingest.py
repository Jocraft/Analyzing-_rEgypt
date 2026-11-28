"""Stage 1: read the raw r/Egypt dumps (zstd-compressed NDJSON) into local parquet tables.

Outputs (local, gitignored):
  data/processed/submissions.parquet
  data/processed/comments.parquet
Outputs (committed, aggregates only):
  results/tables/data_overview.json

Usernames are never stored. Authors are replaced by a salted hash (salt kept in data/cache/),
used only to cap how many posts a single author contributes to samples.
"""
from __future__ import annotations

import hashlib
import html
import json
import re
import secrets
from datetime import datetime, timezone

import pandas as pd

from .paths import CACHE, PROCESSED, TABLES, raw_dump

try:  # Python >= 3.14 ships zstd in the standard library
    from compression import zstd as _zstd

    def _open_zst(path):
        opts = {_zstd.DecompressionParameter.window_log_max: 31}  # dumps use a 2 GB window
        return _zstd.open(path, "rt", encoding="utf-8", errors="replace", options=opts)
except ImportError:  # older Pythons: pip install zstandard
    import io

    import zstandard

    def _open_zst(path):
        fh = open(path, "rb")
        dctx = zstandard.ZstdDecompressor(max_window_size=2**31)
        return io.TextIOWrapper(dctx.stream_reader(fh), encoding="utf-8", errors="replace")

URL_RE = re.compile(r"https?://\S+|www\.\S+|magnet:\?\S+", re.I)
ZWSP_ENTITY_RE = re.compile(r"&?#x200b;?", re.I)   # double-escaped zero-width spaces
USER_MENTION_RE = re.compile(r"(?<![A-Za-z0-9_])/?u/[A-Za-z0-9_-]+", re.I)   # u/name mentions are masked
MD_LINK_RE = re.compile(r"\[([^\]]*)\]\([^)]*\)")
INVISIBLE_RE = re.compile("[​-‏‪-‮⁦-⁩﻿�­]")
WS_RE = re.compile(r"[ \t\r\f\v]+")
DELETED_MARKERS = {"[deleted]", "[removed]", "[deleted by user]", "[removed by reddit]"}
BOT_NAMES = {"automoderator"}


def _salt() -> str:
    p = CACHE / "author_salt.txt"
    if not p.exists():
        p.write_text(secrets.token_hex(16), encoding="utf-8")
    return p.read_text(encoding="utf-8").strip()


def clean_text(s: str | None) -> str:
    if not s:
        return ""
    s = ZWSP_ENTITY_RE.sub(" ", s)
    s = html.unescape(s)
    s = ZWSP_ENTITY_RE.sub(" ", s)
    s = MD_LINK_RE.sub(r"\1", s)
    s = URL_RE.sub(" ", s)
    s = USER_MENTION_RE.sub(" u/[user] ", s)
    s = INVISIBLE_RE.sub("", s)
    s = WS_RE.sub(" ", s)
    s = re.sub(r"\n\s*\n+", "\n", s)
    return s.strip()


def body_status(raw: str | None) -> str:
    raw = (raw or "").strip()
    if raw in ("[removed]", "[removed by reddit]"):
        return "removed"
    if raw in ("[deleted]", "[deleted by user]"):
        return "deleted"
    if not clean_text(raw):
        return "empty"
    return "available"


def iter_dump(path):
    with _open_zst(path) as reader:
        for line in reader:
            try:
                yield json.loads(line)
            except json.JSONDecodeError:
                yield None


def _author_hash(author: str | None, salt: str) -> tuple[str | None, bool]:
    if not author or author in ("[deleted]", "[removed]"):
        return None, True
    return hashlib.sha256((salt + author).encode()).hexdigest()[:16], False


def ingest_submissions(salt: str) -> tuple[pd.DataFrame, dict]:
    rows, bad = [], 0
    for d in iter_dump(raw_dump("submissions")):
        if d is None:
            bad += 1
            continue
        ah, adel = _author_hash(d.get("author"), salt)
        title_raw = d.get("title") or ""
        st = body_status(d.get("selftext"))
        rows.append(
            dict(
                id=d.get("id"),
                created_utc=int(d.get("created_utc") or 0),
                title=clean_text(title_raw) if title_raw.strip() not in DELETED_MARKERS else "",
                body=clean_text(d.get("selftext")) if st == "available" else "",
                body_status=st,
                is_self=bool(d.get("is_self")),
                over_18=bool(d.get("over_18")),
                num_comments=int(d.get("num_comments") or 0),
                score=int(d.get("score") or 0),
                flair=(d.get("link_flair_text") or None),
                removed_by_category=d.get("removed_by_category"),
                author_hash=ah,
                author_deleted=adel,
                is_bot=(d.get("author") or "").lower() in BOT_NAMES,
            )
        )
    df = pd.DataFrame(rows)
    n_raw = len(df)
    n_dup_id = int(df.duplicated("id").sum())
    df = df.drop_duplicates("id", keep="first")
    df["created"] = pd.to_datetime(df["created_utc"], unit="s", utc=True)
    df = df.sort_values("created_utc", kind="stable").reset_index(drop=True)

    # Exact duplicate text posts (reposts / cross-posts of the same body), keep the earliest.
    key = (df["title"].str.lower().str.strip() + "\n" + df["body"].str.lower().str.strip())
    dup_text = (df["body_status"] == "available") & (df["body"].str.len() >= 20) & key.duplicated(keep="first")
    df["dup_text"] = dup_text
    stats = dict(
        n_raw_lines=n_raw + bad,
        n_unparseable=bad,
        n_duplicate_ids=n_dup_id,
        n_unique=len(df),
        n_duplicate_text_posts=int(dup_text.sum()),
        date_min=str(df["created"].min()),
        date_max=str(df["created"].max()),
        body_status=df["body_status"].value_counts().to_dict(),
        author_deleted=int(df["author_deleted"].sum()),
        removed_by_category=df["removed_by_category"].fillna("none").value_counts().to_dict(),
        per_year=df["created"].dt.year.value_counts().sort_index().to_dict(),
        per_year_body_available=df.loc[df.body_status == "available", "created"].dt.year.value_counts().sort_index().to_dict(),
    )
    return df, stats


def ingest_comments(salt: str) -> tuple[pd.DataFrame, dict]:
    rows, bad = [], 0
    for d in iter_dump(raw_dump("comments")):
        if d is None:
            bad += 1
            continue
        raw = d.get("body")
        st = body_status(raw)
        ah, adel = _author_hash(d.get("author"), salt)
        rows.append(
            dict(
                id=d.get("id"),
                link_id=str(d.get("link_id") or "").removeprefix("t3_"),
                is_top_level=str(d.get("parent_id") or "").startswith("t3_"),
                created_utc=int(d.get("created_utc") or 0),
                body=clean_text(raw) if st == "available" else "",
                body_status=st,
                author_hash=ah,
                author_deleted=adel,
                is_bot=(d.get("author") or "").lower() in BOT_NAMES,
            )
        )
    df = pd.DataFrame(rows)
    n_raw = len(df)
    n_dup_id = int(df.duplicated("id").sum())
    df = df.drop_duplicates("id", keep="first").sort_values("created_utc", kind="stable").reset_index(drop=True)
    created = pd.to_datetime(df["created_utc"], unit="s", utc=True)
    stats = dict(
        n_raw_lines=n_raw + bad,
        n_unparseable=bad,
        n_duplicate_ids=n_dup_id,
        n_unique=len(df),
        date_min=str(created.min()),
        date_max=str(created.max()),
        body_status=df["body_status"].value_counts().to_dict(),
        author_deleted=int(df["author_deleted"].sum()),
        bot_comments=int(df["is_bot"].sum()),
        per_year=created.dt.year.value_counts().sort_index().to_dict(),
    )
    return df, stats


MENTION_NAME_RE = re.compile(r"(?<![A-Za-z0-9_])/?u/([A-Za-z0-9_-]{3,})", re.I)


def collect_username_hashes(salt: str) -> int:
    """Salted hashes of all lower-cased author names and u/ mentions (local; see src/privacy.py)."""
    from .privacy import HASH_FILE, salted
    hashes = set()
    for kind, fields in (("submissions", ("title", "selftext")), ("comments", ("body",))):
        for d in iter_dump(raw_dump(kind)):
            if d is None:
                continue
            a = d.get("author")
            if a and a not in ("[deleted]", "[removed]"):
                hashes.add(salted(a, salt))
            for f in fields:
                for m in MENTION_NAME_RE.findall(d.get(f) or ""):
                    hashes.add(salted(m, salt))
    HASH_FILE.write_text("\n".join(sorted(hashes)), encoding="utf-8")
    return len(hashes)


def main():
    salt = _salt()
    print("username hashes:", collect_username_hashes(salt))
    sub, s_stats = ingest_submissions(salt)
    sub.to_parquet(PROCESSED / "submissions.parquet", index=False)
    print(f"submissions: {len(sub):,} unique; body available {s_stats['body_status'].get('available', 0):,}")
    com, c_stats = ingest_comments(salt)
    com.to_parquet(PROCESSED / "comments.parquet", index=False)
    print(f"comments: {len(com):,} unique; body available {c_stats['body_status'].get('available', 0):,}")
    overview = dict(
        generated_utc=datetime.now(timezone.utc).isoformat(timespec="seconds"),
        source="Pushshift-style r/Egypt subreddit dumps (data/raw/*.zst)",
        submissions=s_stats,
        comments=c_stats,
    )
    (TABLES / "data_overview.json").write_text(json.dumps(overview, indent=2, default=str), encoding="utf-8")


if __name__ == "__main__":
    main()
