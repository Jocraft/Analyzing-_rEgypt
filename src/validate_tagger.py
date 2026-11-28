"""Validate the token tagger on a stratified, hand-checked sample of Latin-script tokens.

  python -m src.validate_tagger sample --set dev  --per-stratum 20
  python -m src.validate_tagger sample --set test --per-stratum 50
  (fill the `gold` column of data/labeling/tagger_validation_<set>.csv with EN / AZ / OTH)
  python -m src.validate_tagger score  --set test

Gold-label conventions
  EN   English words, incl. internet slang and Arabic loanwords established in English dictionaries
       (falafel, hummus, imam, ramadan, eid, hijab, halal, haram, sheikh)
  AZ   Egyptian/Arabic words written in Latin letters (keda, mesh, 3ashan, habibi, inshallah, wasta, koshary)
  OTH  proper names (people, places, brands, institutions), numbers/alphanumerics, laughter, other languages

Arabic-script tokens are not sampled: the script test is deterministic.
The sample sheet does not show the tagger's prediction (blind labelling); predictions and strata
are kept in a separate key file. Sample sheets contain short text snippets and stay in data/labeling/.
"""
from __future__ import annotations

import argparse
import json

import numpy as np
import pandas as pd

from .langtag import Tagger
from .paths import LABELING, PROCESSED, TABLES

STRATA = ["AZ_digit_rule", "AZ_lexicon", "AZ_affinity_or_context",
          "EN_in_post_with_AZ", "EN_in_post_without_AZ", "OTH_latin"]
CTX = 8


def stratum(label: str, src: str, post_has_az: bool) -> str | None:
    if label == "AZ":
        return {"digit_rule": "AZ_digit_rule", "arabizi_lexicon": "AZ_lexicon"}.get(src, "AZ_affinity_or_context")
    if label == "EN":
        return "EN_in_post_with_AZ" if post_has_az else "EN_in_post_without_AZ"
    if label == "OTH" and src != "arabic_script":
        return "OTH_latin"
    return None


# English strata are oversampled because Arabizi recall is decided by how few Arabizi tokens hide there.
SIZE_MULTIPLIER = {"EN_in_post_with_AZ": 2.5, "EN_in_post_without_AZ": 2.5, "OTH_latin": 0.75}


def sample(set_name: str, per_stratum: int, seed: int):
    rng = np.random.default_rng(seed)
    size = {s: int(round(per_stratum * SIZE_MULTIPLIER.get(s, 1.0))) for s in STRATA}
    tagger = Tagger()
    sub = pd.read_parquet(PROCESSED / "submissions_tagged.parquet", columns=["text", "in_corpus"])
    texts = sub.loc[sub["in_corpus"], "text"]
    exclude = set()
    for other in LABELING.glob("tagger_validation_*_key.parquet"):
        if other.stem != f"tagger_validation_{set_name}_key":
            k = pd.read_parquet(other)
            exclude |= set(zip(k["doc"], k["pos"]))
    # Reservoir sampling per stratum (Algorithm R) + population counts for weights.
    N = {s: 0 for s in STRATA}
    res = {s: [] for s in STRATA}
    for doc, text in texts.items():
        det = tagger.tag_detailed(text)
        has_az = any(l == "AZ" for _, _, l, _ in det)
        for pos, (w, scr, lab, src) in enumerate(det):
            s = stratum(lab, src, has_az)
            if s is None:
                continue
            N[s] += 1
            if (doc, pos) in exclude:
                continue
            item = (doc, pos, lab, src)
            if len(res[s]) < size[s]:
                res[s].append(item)
            else:
                j = rng.integers(0, N[s])
                if j < size[s]:
                    res[s][j] = item
    rows = []
    for s in STRATA:
        for doc, pos, lab, src in res[s]:
            det = tagger.tag_detailed(texts[doc])
            toks = [w for w, _, _, _ in det]
            rows.append(dict(doc=doc, pos=pos, stratum=s, pred=lab, source=src, token=toks[pos],
                             left=" ".join(toks[max(0, pos - CTX):pos]), right=" ".join(toks[pos + 1:pos + 1 + CTX])))
    df = pd.DataFrame(rows).sample(frac=1, random_state=seed).reset_index(drop=True)
    df.insert(0, "item", np.arange(1, len(df) + 1))
    df[["item", "doc", "pos", "stratum", "pred", "source", "token"]].assign(
        N_stratum=df["stratum"].map(N)).to_parquet(LABELING / f"tagger_validation_{set_name}_key.parquet")
    sheet = df[["item", "left", "token", "right"]].assign(gold="")
    sheet.to_csv(LABELING / f"tagger_validation_{set_name}.csv", index=False, encoding="utf-8-sig")
    print(f"wrote {len(sheet)} items; population per stratum: {N}")


def _estimate(key: pd.DataFrame) -> dict:
    """Population-weighted confusion over Latin tokens (weights = N_stratum / n_stratum)."""
    key = key.reset_index(drop=True)
    n_s = key.groupby("stratum")["item"].transform("count")
    w = key["N_stratum"] / n_s
    labs = ["EN", "AZ", "OTH"]
    conf = (key.assign(w=w).groupby(["pred", "gold"])["w"].sum().unstack(fill_value=0)
            .reindex(index=labs, columns=labs, fill_value=0))
    total = conf.values.sum()
    out = {"accuracy": float(np.trace(conf.values) / total)}
    for l in ["EN", "AZ"]:
        tp = conf.loc[l, l]
        out[f"precision_{l}"] = float(tp / conf.loc[l].sum()) if conf.loc[l].sum() else np.nan
        out[f"recall_{l}"] = float(tp / conf[l].sum()) if conf[l].sum() else np.nan
        out[f"f1_{l}"] = float(2 * out[f"precision_{l}"] * out[f"recall_{l}"] /
                               (out[f"precision_{l}"] + out[f"recall_{l}"]))
    return out


def score(set_name: str, n_boot: int = 2000, seed: int = 0):
    key = pd.read_parquet(LABELING / f"tagger_validation_{set_name}_key.parquet")
    gold = pd.read_csv(LABELING / f"tagger_validation_{set_name}.csv", encoding="utf-8-sig", keep_default_na=False)
    key = key.merge(gold[["item", "gold"]], on="item")
    key["gold"] = key["gold"].str.strip().str.upper()
    key = key[key["gold"].isin(["EN", "AZ", "OTH"])]
    point = _estimate(key)
    rng = np.random.default_rng(seed)
    boots = []
    for _ in range(n_boot):
        b = pd.concat([g.sample(len(g), replace=True, random_state=int(rng.integers(1 << 31)))
                       for _, g in key.groupby("stratum")])
        boots.append(_estimate(b))
    B = pd.DataFrame(boots)
    res = {k: dict(estimate=round(v, 4), ci95=[round(float(B[k].quantile(.025)), 4), round(float(B[k].quantile(.975)), 4)])
           for k, v in point.items()}
    per_stratum = (key.assign(correct=key["pred"] == key["gold"]).groupby("stratum")
                   .agg(n=("item", "count"), accuracy=("correct", "mean"), N_population=("N_stratum", "first")))
    out = dict(set=set_name, n_labelled=int(len(key)), labeller="Claude (AI assistant), blind to predictions; "
               "pending spot-check by the author", population_weighted=res,
               per_stratum=per_stratum.round(4).reset_index().to_dict(orient="records"),
               confusion_sample=pd.crosstab(key["pred"], key["gold"]).to_dict())
    (TABLES / f"tagger_validation_{set_name}.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(json.dumps(out, indent=2))
    errs = key[key["pred"] != key["gold"]]
    print(errs[["item", "stratum", "source", "token", "pred", "gold"]].to_string())



# ---------------------------------------------------------------------------------------------
# Post-level check of `has_az` (the quantity the analysis actually uses).
#   P_neg: posts predicted to contain NO Arabizi (with >= 5 English tokens). The sheet lists each
#          post's distinct Latin words except very frequent clear-English words (affinity label EN,
#          seen >= 300 times), so a reader can scan for Arabizi the tagger missed.
#   P_pos: posts predicted to contain Arabizi; the sheet lists the predicted-Arabizi tokens in context.
# ---------------------------------------------------------------------------------------------

def sample_posts(n_neg: int = 100, n_pos: int = 60, seed: int = 99):
    tagger = Tagger()
    aff = pd.read_csv(TABLES / "tagger_affinity_lexicon.tsv", sep="\t", keep_default_na=False)
    common_en = set(aff[(aff["label"] == "EN") & (aff["n"] >= 300)]["word"])
    sub = pd.read_parquet(PROCESSED / "submissions_tagged.parquet", columns=["text", "in_corpus", "has_az", "n_en"])
    c = sub[sub["in_corpus"]]
    neg = c[(~c["has_az"]) & (c["n_en"] >= 5)].sample(n_neg, random_state=seed)
    pos = c[c["has_az"]].sample(n_pos, random_state=seed)
    rows = []
    for doc, text in neg["text"].items():
        det = tagger.tag_detailed(text)
        words = sorted({w for w, s, l, _ in det if s == "lat" and l in ("EN", "OTH") and len(w) > 1 and w not in common_en})
        rows.append(dict(set="P_neg", doc=doc, show=" ".join(words)))
    for doc, text in pos["text"].items():
        det = tagger.tag_detailed(text)
        toks = [w for w, *_ in det]
        snips = [f"{' '.join(toks[max(0, i-3):i])} [[{w}]] {' '.join(toks[i+1:i+4])}"
                 for i, (w, s, l, _) in enumerate(det) if l == "AZ"][:6]
        rows.append(dict(set="P_pos", doc=doc, show=" | ".join(snips)))
    df = pd.DataFrame(rows)
    df.insert(0, "item", np.arange(1, len(df) + 1))
    df["gold"] = ""
    df.to_csv(LABELING / "tagger_validation_posts.csv", index=False, encoding="utf-8-sig")
    meta = dict(N_pred_pos=int(c["has_az"].sum()), N_pred_neg_with_en=int(((~c["has_az"]) & (c["n_en"] >= 5)).sum()),
                N_corpus=int(len(c)))
    (LABELING / "tagger_validation_posts_meta.json").write_text(json.dumps(meta), encoding="utf-8")
    print(meta)


def score_posts(n_boot: int = 5000, seed: int = 0):
    """gold for P_neg: number of Arabizi word types the tagger missed (0 = none);
       gold for P_pos: 1 if the post truly contains Arabizi, 0 if every predicted-AZ token was a false alarm."""
    df = pd.read_csv(LABELING / "tagger_validation_posts.csv", encoding="utf-8-sig", keep_default_na=False)
    meta = json.loads((LABELING / "tagger_validation_posts_meta.json").read_text(encoding="utf-8"))
    df["g"] = pd.to_numeric(df["gold"], errors="coerce")
    neg = (df.loc[df["set"] == "P_neg", "g"] > 0).astype(float).to_numpy()
    pos = (df.loc[df["set"] == "P_pos", "g"] > 0).astype(float).to_numpy()

    def est(neg, pos):
        fnr = neg.mean()                       # share of predicted-negative posts that do contain Arabizi
        ppv = pos.mean()                       # share of predicted-positive posts that truly contain Arabizi
        tp = meta["N_pred_pos"] * ppv
        fn = meta["N_pred_neg_with_en"] * fnr
        return dict(post_precision=ppv, post_miss_rate_among_predicted_negative=fnr, post_recall=tp / (tp + fn))
    point = est(neg, pos)
    rng = np.random.default_rng(seed)
    B = pd.DataFrame([est(rng.choice(neg, neg.size), rng.choice(pos, pos.size)) for _ in range(n_boot)])
    # stricter variant: posts with >= 2 predicted Arabizi tokens (names usually trigger only one)
    pp = df[df["set"] == "P_pos"]
    multi = pp[pp["show"].str.count(r"\[\[") >= 2]
    strict = dict(n=int(len(multi)), precision=round(float((multi["g"] > 0).mean()), 4))
    out = dict(n_pred_negative_checked=int(neg.size), n_pred_positive_checked=int(pos.size),
               precision_if_at_least_2_arabizi_tokens=strict,
               labeller="Claude (AI assistant); pending spot-check by the author", population=meta,
               **{k: dict(estimate=round(float(v), 4),
                          ci95=[round(float(B[k].quantile(.025)), 4), round(float(B[k].quantile(.975)), 4)])
                  for k, v in point.items()})
    (TABLES / "tagger_validation_posts.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["sample", "score", "sample-posts", "score-posts"])
    ap.add_argument("--set", default="test")
    ap.add_argument("--per-stratum", type=int, default=50)
    ap.add_argument("--seed", type=int, default=None)
    a = ap.parse_args()
    seed = a.seed if a.seed is not None else {"dev": 11, "test": 2026}.get(a.set, 7)
    {"sample": lambda: sample(a.set, a.per_stratum, seed), "score": lambda: score(a.set),
     "sample-posts": sample_posts, "score-posts": score_posts}[a.cmd]()
