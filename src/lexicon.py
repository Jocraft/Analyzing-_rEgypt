"""Stage 3: trilingual loneliness / distress lexicon (English, Arabic script, Arabizi).

  python -m src.lexicon match     # flag every post (and comment) with lexicon hits
  python -m src.lexicon expand    # log-odds candidates for careful, manual lexicon expansion

The lexicon lives in src/lexicons/distress_lexicon.tsv (seed + reviewed expansion terms).
Tiers: `core` = first-person expressions with high expected precision; `broad` = topic words
(therapy, anxiety, isolation, making friends) that also occur outside personal distress.
Lexicon hits are used (a) to stratify the labelling sample and (b) as a baseline detector.
Their precision is measured against labels, never assumed.
"""
from __future__ import annotations

import argparse
import json
import re
from collections import Counter

import numpy as np
import pandas as pd

from .langtag import tokenize
from .paths import LEXICONS, PROCESSED, TABLES

AR = "ء-ي"
PLACEHOLDERS = {
    "{B}": rf"(?<![{AR}٠-٩])",
    "{E}": rf"(?![{AR}])",
    "{P}": r"(?:وال|بال|فال|كال|لل|ال|و|ف|ب|ل|ك)?",
}
DIACRITICS = re.compile("[ً-ْٰـ]")


def normalize(text: str) -> str:
    t = (text or "").lower().replace("’", "'")
    t = DIACRITICS.sub("", t)
    t = re.sub("[إأآٱ]", "ا", t).replace("ى", "ي").replace("ة", "ه")
    t = re.sub(rf"([{AR}])\1{{2,}}", r"\1", t)      # Arabic elongation (وحيييد -> وحيد)
    t = re.sub(r"([a-z])\1{2,}", r"\1\1", t)        # Latin elongation (soooo -> soo)
    return t


def load_lexicon() -> pd.DataFrame:
    lex = pd.read_csv(LEXICONS / "distress_lexicon.tsv", sep="\t", keep_default_na=False, comment=None)
    pats = []
    for p in lex["pattern"]:
        for k, v in PLACEHOLDERS.items():
            p = p.replace(k, v)
        pats.append(re.compile(p))
    lex["rx"] = pats
    return lex


class Lexicon:
    def __init__(self):
        self.lex = load_lexicon()
        self.rows = list(self.lex[["id", "category", "tier", "form", "rx"]].itertuples(index=False))

    def match(self, text: str) -> list[str]:
        t = normalize(text)
        return [r.id for r in self.rows if r.rx.search(t)]

    def flags(self, ids: list[str]) -> dict:
        meta = self.lex.set_index("id")
        out = {}
        for cat, c in (("loneliness", "L"), ("distress", "D")):
            for tier in ("core", "broad"):
                out[f"lex_{c}_{tier}"] = any(meta.at[i, "category"] == cat and meta.at[i, "tier"] == tier for i in ids)
            out[f"lex_{c}_forms"] = "+".join(sorted({meta.at[i, "form"] for i in ids if meta.at[i, "category"] == cat}))
        out["lex_any_core"] = out["lex_L_core"] or out["lex_D_core"]
        out["lex_ids"] = ",".join(ids)
        return out


_LX = None


def _match_chunk(texts: list[str]) -> list[dict]:
    global _LX
    if _LX is None:
        _LX = Lexicon()
    return [_LX.flags(_LX.match(t)) for t in texts]


def _flags_parallel(texts: list[str], procs: int = 8, chunk: int = 5000) -> pd.DataFrame:
    from multiprocessing import Pool
    parts = [texts[i:i + chunk] for i in range(0, len(texts), chunk)]
    with Pool(procs) as pool:
        res = pool.map(_match_chunk, parts)
    return pd.DataFrame([r for part in res for r in part])


def _entry_counts(ids: pd.Series) -> pd.Series:
    return ids[ids != ""].str.split(",").explode().value_counts()


def match_all():
    lx = Lexicon()
    sub = pd.read_parquet(PROCESSED / "submissions_tagged.parquet")
    f = _flags_parallel(sub["text"].tolist())
    f.index = sub.index
    sub = sub.drop(columns=[c for c in f.columns if c in sub.columns]).join(f)
    sub.to_parquet(PROCESSED / "submissions_tagged.parquet", index=False)

    com = pd.read_parquet(PROCESSED / "comments.parquet", columns=["id", "body", "body_status", "is_bot"])
    com = com[(com["body_status"] == "available") & ~com["is_bot"]]
    ct = pd.read_parquet(PROCESSED / "comments_tagged.parquet")
    body = com.set_index("id")["body"]
    cf = _flags_parallel(body.reindex(ct["id"]).fillna("").tolist())
    cf.index = ct.index
    ct = ct.drop(columns=[c for c in cf.columns if c in ct.columns]).join(cf)
    ct.to_parquet(PROCESSED / "comments_tagged.parquet", index=False)

    # Aggregate hit counts per lexicon entry (no text).
    c = sub[sub["in_corpus"]]
    hs, hc = _entry_counts(c["lex_ids"]), _entry_counts(ct.loc[ct["in_corpus"], "lex_ids"])
    tab = lx.lex[["id", "category", "tier", "form", "source", "gloss"]].copy()
    tab["posts_matched"] = tab["id"].map(hs).fillna(0).astype(int)
    tab["comments_matched"] = tab["id"].map(hc).fillna(0).astype(int)
    tab.to_csv(TABLES / "lexicon_hits.csv", index=False)
    summary = {k: dict(posts=int(c[k].sum()), comments=int(ct.loc[ct["in_corpus"], k].sum()))
               for k in ["lex_L_core", "lex_L_broad", "lex_D_core", "lex_D_broad", "lex_any_core"]}
    summary["n_posts_corpus"] = int(len(c))
    summary["n_comments_corpus"] = int(ct["in_corpus"].sum())
    (TABLES / "lexicon_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


def log_odds_dirichlet(c1: Counter, c2: Counter, prior: Counter, a0: float = 1000.0) -> pd.DataFrame:
    """Monroe, Colaresi & Quinn (2008) log-odds ratio with informative Dirichlet prior; returns z-scores."""
    n1, n2, n0 = sum(c1.values()), sum(c2.values()), sum(prior.values())
    rows = []
    for w, p in prior.items():
        a = a0 * p / n0
        y1, y2 = c1.get(w, 0), c2.get(w, 0)
        d = np.log((y1 + a) / (n1 + a0 - y1 - a)) - np.log((y2 + a) / (n2 + a0 - y2 - a))
        var = 1.0 / (y1 + a) + 1.0 / (y2 + a)
        rows.append((w, y1, y2, d / np.sqrt(var)))
    return pd.DataFrame(rows, columns=["word", "n_target", "n_rest", "z"]).sort_values("z", ascending=False)


def expand(top: int = 120, min_docs: int = 20):
    sub = pd.read_parquet(PROCESSED / "submissions_tagged.parquet")
    c = sub[sub["in_corpus"]]
    out = {}
    for cat in ("L", "D"):
        tgt = c[f"lex_{cat}_core"]
        c1, c2, df_ = Counter(), Counter(), Counter()
        for text, is_t in zip(c["text"], tgt):
            toks = {normalize(w) for w, _ in tokenize(text)}
            (c1 if is_t else c2).update(toks)     # document frequency
            df_.update(toks)
        prior = Counter({w: n for w, n in df_.items() if n >= min_docs})
        res = log_odds_dirichlet(c1, c2, prior)
        res["script"] = np.where(res["word"].str.contains(f"[{AR}]"), "arabic", "latin")
        out[cat] = res
        from .privacy import drop_usernames
        drop_usernames(res.groupby("script").head(top)).to_csv(
            TABLES / f"lexicon_expansion_candidates_{cat}.csv", index=False, float_format="%.3f")
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["match", "expand"])
    a = ap.parse_args()
    match_all() if a.cmd == "match" else expand()
