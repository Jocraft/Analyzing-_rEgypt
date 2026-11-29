"""Stage 6b: within-post script choice.

In posts that express distress and mix Arabic script with Latin script, are the sentences in which the author
expresses their own feelings more often written in Arabic script than the other sentences of the SAME post?
Comparing sentences within a post holds the person, the topic and the moment constant.

  python -m src.sentences label     # LLM marks feeling-sentences (cached: data/cache/llm_sentences.jsonl)
  python -m src.sentences analyse   # results/tables/E_sentence_script_choice.json

Sentence script comes from the token tagger (Arabic script if >= 50% of the sentence's language tokens are
Arabic script, else Latin = English and/or Arabizi). Whether a sentence expresses the author's own feelings is
an LLM-assisted judgement, made on the meaning with the instruction that script does not matter.
"""
from __future__ import annotations

import argparse
import json
import re

import numpy as np
import pandas as pd

from .langtag import Tagger
from .llm_label import PRIMARY_MODEL, Cache, Client, text_key
from .paths import CACHE, PROCESSED, TABLES

SENT_SPLIT = re.compile(r"(?<=[.!?؟؛…])\s+|\n+")
MIN_TOK, MAX_SENT, MAX_SENT_CHARS, POSTS_PER_REQ = 3, 25, 300, 3
SENT_CACHE = CACHE / "llm_sentences.jsonl"

SENT_SYSTEM = """You read Reddit posts from r/Egypt. Each post below is split into numbered sentences; sentences may
be in English, Egyptian Arabic (Arabic script) or Franco-Arabic (Latin letters with digits), often mixed.

For each post, list the numbers of the sentences in which the AUTHOR expresses their OWN feelings or emotional
state (for example sadness, loneliness, fear, anxiety, despair, hurt, shame, feeling empty, overwhelmed or
exhausted). Do NOT include sentences that only state facts or events, ask questions, give opinions about other
people or society, or ask for advice. Judge the meaning only: the language or script of a sentence must not
affect your answer.

Return ONLY JSON of the form {"P1": [2, 5], "P2": [], "P3": [1]}."""


def split_sentences(text: str) -> list[str]:
    return [p.strip() for p in SENT_SPLIT.split(text or "") if p and p.strip()]


def sentence_script(labels: list[str]) -> str | None:
    lang = [l for l in labels if l in ("EN", "AR", "AZ")]
    if len(lang) < MIN_TOK:
        return None
    return "AR" if lang.count("AR") / len(lang) >= 0.5 else "LAT"


def build_units() -> pd.DataFrame:
    """Sentences of mixed-script distress posts (primary LLM labels, all sample waves)."""
    from .analysis import load_silver
    s = load_silver()
    s = s[(s["label2"] == "distress") & (s["n_ar"] >= 2) & ((s["n_en"] + s["n_az"]) >= 2)]
    tagger = Tagger()
    rows = []
    for r in s.itertuples():
        sents = split_sentences(r.text)[:MAX_SENT]
        units = []
        for i, sent in enumerate(sents):
            _, labels = tagger.tag(sent)
            sc = sentence_script(labels)
            if sc:
                units.append(dict(sample_id=r.sample_id, sent_no=len(units) + 1, script=sc,
                                  n_tok=sum(l in ("EN", "AR", "AZ") for l in labels),
                                  has_az=("AZ" in labels), text=sent[:MAX_SENT_CHARS]))
        if len({u["script"] for u in units}) == 2:      # post must have both Arabic- and Latin-script sentences
            rows.extend(units)
    return pd.DataFrame(rows)


def label(max_requests: int = 250):
    u = build_units()
    cache = Cache(SENT_CACHE)
    client = Client("nim", PRIMARY_MODEL)
    posts = []
    for sid, d in u.groupby("sample_id", sort=False):
        block = "\n".join(f"{r.sent_no}. {r.text}" for r in d.itertuples())
        posts.append((sid, block, text_key(block)))
    pending = [p for p in posts if cache.d.get((client.model, "s1", p[2])) is None]
    print(f"sentences: {len(u)} in {len(posts)} posts; {len(pending)} posts pending")
    n_req = 0
    for b in range(0, len(pending), POSTS_PER_REQ):
        if n_req >= max_requests:
            break
        batch = pending[b:b + POSTS_PER_REQ]
        user = "\n\n".join(f"### P{i}\n{blk}" for i, (_, blk, _) in enumerate(batch, 1))
        try:
            content = client.chat(user, max_tokens=60 * len(batch) + 40, system=SENT_SYSTEM)
        except RuntimeError as e:
            print("sentence batch skipped:", e)
            content = ""
        n_req += 1
        m = re.search(r"\{.*\}", content, re.S)
        try:
            obj = json.loads(m.group(0)) if m else {}
        except json.JSONDecodeError:
            obj = {}
        for i, (sid, blk, k) in enumerate(batch, 1):
            v = obj.get(f"P{i}")
            if isinstance(v, list) and all(isinstance(x, int) for x in v):
                cache.put(dict(model=client.model, prompt_version="s1", key=k, emo=v))
        if n_req % 20 == 0:
            print(f"sentences: {n_req} requests")
    export(u, cache, client.model)


def export(u=None, cache=None, model=PRIMARY_MODEL):
    u = build_units() if u is None else u
    cache = Cache(SENT_CACHE) if cache is None else cache
    out = []
    for sid, d in u.groupby("sample_id", sort=False):
        block = "\n".join(f"{r.sent_no}. {r.text}" for r in d.itertuples())
        c = cache.d.get((model, "s1", text_key(block)))
        if c is None:
            continue
        emo = set(c["emo"])
        out.append(d.drop(columns="text").assign(emo=d["sent_no"].isin(emo)))
    res = pd.concat(out) if out else pd.DataFrame()
    res.to_parquet(PROCESSED / "sentences.parquet", index=False)   # no text
    print("sentences exported:", len(res))


def analyse(B: int = 5000, seed: int = 0):
    p = PROCESSED / "sentences.parquet"
    if not p.exists():
        print("sentence analysis skipped: run `python -m src.sentences label` first")
        return
    d = pd.read_parquet(p)
    d["ar"] = (d["script"] == "AR").astype(float)
    per = d.groupby("sample_id").agg(n=("ar", "size"), n_emo=("emo", "sum"))
    inf_ids = per[(per["n_emo"] > 0) & (per["n_emo"] < per["n"])].index
    di = d[d["sample_id"].isin(inf_ids)]
    g = di.groupby(["sample_id", "emo"])["ar"].mean().unstack()
    diffs = (g[True] - g[False]).to_numpy()
    rng = np.random.default_rng(seed)
    boot = np.array([rng.choice(diffs, diffs.size).mean() for _ in range(B)])
    pooled = d.groupby("emo")["ar"].mean()
    post_ids = d["sample_id"].unique()
    pb, pf, po = [], [], []
    di_idx = d.set_index("sample_id")
    for _ in range(B // 5):
        ids = rng.choice(post_ids, post_ids.size)
        sel = di_idx.loc[ids]
        pr = sel.groupby("emo")["ar"].mean()
        pf.append(pr.get(True, np.nan))
        po.append(pr.get(False, np.nan))
        pb.append(pf[-1] - po[-1])
    pb, pf, po = np.asarray(pb), np.asarray(pf), np.asarray(po)
    tok = d.groupby("emo")["n_tok"].mean()

    # Length control: linear probability model with post fixed effects (within-post demeaning),
    # ar ~ feeling + log(sentence length), bootstrap over posts.
    def fe_coef(dd: pd.DataFrame) -> float:
        x = dd[["ar", "emo_f", "loglen", "sample_id"]].copy()
        for col in ["ar", "emo_f", "loglen"]:
            x[col] = x[col] - x.groupby("sample_id")[col].transform("mean")
        X = x[["emo_f", "loglen"]].to_numpy()
        beta, *_ = np.linalg.lstsq(X, x["ar"].to_numpy(), rcond=None)
        return float(beta[0])

    di = di.assign(emo_f=di["emo"].astype(float), loglen=np.log(di["n_tok"]))
    fe_point = fe_coef(di)
    groups = {k: g for k, g in di.groupby("sample_id")}
    keys = np.array(list(groups))
    fe_boot = []
    for _ in range(1000):
        pick = rng.choice(keys, keys.size)
        bd = pd.concat([groups[k].assign(sample_id=i) for i, k in enumerate(pick)])
        fe_boot.append(fe_coef(bd))
    fe_boot = np.asarray(fe_boot)
    out = dict(
        model=PRIMARY_MODEL, note="LLM-assisted sentence judgements; script from the token tagger",
        n_posts=int(d["sample_id"].nunique()), n_sentences=int(len(d)),
        n_feeling_sentences=int(d["emo"].sum()), n_informative_posts=int(len(inf_ids)),
        pooled_share_arabic=dict(feeling=float(pooled.get(True, np.nan)), other=float(pooled.get(False, np.nan)),
                                 feeling_ci95=[float(np.nanquantile(pf, .025)), float(np.nanquantile(pf, .975))],
                                 other_ci95=[float(np.nanquantile(po, .025)), float(np.nanquantile(po, .975))],
                                 diff=float(pooled.get(True, np.nan) - pooled.get(False, np.nan)),
                                 ci95=[float(np.nanquantile(pb, .025)), float(np.nanquantile(pb, .975))]),
        within_post_diff=dict(estimate=float(diffs.mean()), ci95=[float(np.quantile(boot, .025)), float(np.quantile(boot, .975))],
                              share_posts_positive=float((diffs > 0).mean()), share_posts_negative=float((diffs < 0).mean())),
        mean_tokens=dict(feeling=float(tok.get(True, np.nan)), other=float(tok.get(False, np.nan))),
        within_post_length_adjusted=dict(
            model="linear probability, post fixed effects, + log sentence length; informative posts",
            estimate=fe_point, ci95=[float(np.quantile(fe_boot, .025)), float(np.quantile(fe_boot, .975))]),
    )
    (TABLES / "E_sentence_script_choice.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["label", "analyse"])
    ap.add_argument("--max-requests", type=int, default=250)
    a = ap.parse_args()
    label(a.max_requests) if a.cmd == "label" else analyse()
