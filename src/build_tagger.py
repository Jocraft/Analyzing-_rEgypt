"""Stage 2a: derive the tagger's frequent-word affinity lexicon (rule 6 in langtag.py).

Outputs:
  data/processed/tagger_affinity_lexicon.tsv  (local; full word list used by the tagger)
  results/tables/tagger_affinity_az_words.csv  (committed; Arabizi-labelled words only: >= 20 uses by
                                                >= 10 distinct authors, words matching any username removed)
  results/tables/tagger_affinity_meta.json
"""
import json

import pandas as pd

from .langtag import AFFINITY_FILE, build_affinity
from .paths import PROCESSED, TABLES
from .privacy import drop_usernames


def corpus_texts():
    """(text, author_hash) pairs; author hashes are only used to count distinct authors per word."""
    sub = pd.read_parquet(PROCESSED / "submissions.parquet", columns=["title", "body", "author_hash"])
    com = pd.read_parquet(PROCESSED / "comments.parquet", columns=["body", "is_bot", "body_status", "author_hash"])
    com = com[(~com["is_bot"]) & (com["body_status"] == "available")]
    yield from zip(sub["title"] + "\n" + sub["body"], sub["author_hash"])
    yield from zip(com["body"], com["author_hash"])


def main():
    df, meta = build_affinity(corpus_texts())
    df.to_csv(AFFINITY_FILE, sep="\t", index=False)
    az = drop_usernames(df[df["label"] == "AZ"])
    az.to_csv(TABLES / "tagger_affinity_az_words.csv", index=False)
    meta["n_words"] = int(len(df))
    meta["n_words_az"] = int((df["label"] == "AZ").sum())
    meta["n_az_words_committed_after_username_filter"] = int(len(az))
    (TABLES / "tagger_affinity_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(meta)


if __name__ == "__main__":
    main()
