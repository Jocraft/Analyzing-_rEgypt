"""Stage 7: do off-the-shelf monolingual classifiers miss distress more often in mixed text?

Two small Hugging Face models, run on CPU (or GPU with --device cuda):
  EN  j-hartmann/emotion-english-distilroberta-base   (7 emotions; English only)
      decision rule fixed in advance: distress if the top emotion is sadness or fear
      continuous score: P(sadness) + P(fear)
  AR  CAMeL-Lab/bert-base-arabic-camelbert-da-sentiment (positive/negative/neutral; dialectal Arabic)
      decision rule fixed in advance: distress if the top label is negative
      continuous score: P(negative)
Systems evaluated: EN alone, AR alone, UNION (either fires), ROUTED (AR model if >= 50% of the post's
language tokens are Arabic script, else EN model; what a practical bilingual pipeline would do).

Reference labels: distress = loneliness OR other_distress.
  gold   = the author's manual labels (200 posts) -- primary
  silver = LLM-assisted labels on the 1,500-post sample, weighted to the corpus -- secondary
Metrics per language group (English / Arabic / Mixed-Arabizi): recall (sensitivity), false-positive
rate on non-distress posts, and ROC-AUC of the continuous score; stratified-bootstrap 95% CIs.
"""
from __future__ import annotations

import argparse
import json

import numpy as np
import pandas as pd

from .paths import CACHE, PROCESSED, TABLES

MODELS = {
    "EN": "j-hartmann/emotion-english-distilroberta-base",
    "AR": "CAMeL-Lab/bert-base-arabic-camelbert-da-sentiment",
}
GROUPS = ["English", "Arabic", "Mixed/Arabizi"]


def score_texts(texts: list[str], device: str = "cpu", batch: int = 16) -> pd.DataFrame:
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    out = {}
    for name, mid in MODELS.items():
        tok = AutoTokenizer.from_pretrained(mid)
        model = AutoModelForSequenceClassification.from_pretrained(mid).to(device).eval()
        id2label = {int(k): v.lower() for k, v in model.config.id2label.items()}
        probs = []
        with torch.no_grad():
            for i in range(0, len(texts), batch):
                enc = tok(texts[i:i + batch], truncation=True, max_length=512, padding=True, return_tensors="pt").to(device)
                probs.append(torch.softmax(model(**enc).logits, -1).cpu().numpy())
        P = np.vstack(probs)
        labs = [id2label[j] for j in range(P.shape[1])]
        top = np.array(labs)[P.argmax(1)]
        if name == "EN":
            s = P[:, labs.index("sadness")] + P[:, labs.index("fear")]
            out["EN_score"], out["EN_pred"], out["EN_top"] = s, np.isin(top, ["sadness", "fear"]), top
        else:
            s = P[:, labs.index("negative")]
            out["AR_score"], out["AR_pred"], out["AR_top"] = s, top == "negative", top
        print(name, mid, "done")
    return pd.DataFrame(out)


COLAB_SCORES = CACHE / "model_scores_by_text.csv.gz"   # produced by notebooks/colab_model_scores.ipynb


def _text_key(t: str) -> str:
    import hashlib
    return hashlib.sha256(t.encode("utf-8")).hexdigest()[:20]


def run_models(device: str = "cpu") -> bool:
    """Scores for the sample: cached > Colab file (joined by text hash) > local inference."""
    samp = pd.read_parquet(PROCESSED / "llm_sample.parquet")
    cache = CACHE / "model_scores.parquet"
    if cache.exists():
        sc = pd.read_parquet(cache)
        if set(sc["sample_id"]) >= set(samp["sample_id"]):
            print("using cached model scores")
            return True
    if COLAB_SCORES.exists():
        col = pd.read_csv(COLAB_SCORES)
        keyed = samp[["sample_id"]].assign(text_key=samp["text"].map(_text_key))
        sc = keyed.merge(col, on="text_key", how="left").drop(columns="text_key")
        missing = int(sc["EN_score"].isna().sum())
        print(f"Colab scores joined by text hash; {missing} of {len(sc)} sample posts unmatched")
        if missing == 0:
            sc.to_parquet(cache, index=False)
            return True
    try:
        import transformers  # noqa: F401
    except ImportError:
        print("SKIPPED: no model scores (run notebooks/colab_model_scores.ipynb or install transformers)")
        return False
    sc = score_texts(samp["text"].tolist(), device=device)
    sc.insert(0, "sample_id", samp["sample_id"].to_numpy())
    sc.to_parquet(cache, index=False)
    return True


def _auc(y, s, w):
    """Weighted ROC-AUC (probability a random positive outscores a random negative)."""
    y, s, w = np.asarray(y, bool), np.asarray(s, float), np.asarray(w, float)
    if y.all() or (~y).all():
        return np.nan
    order = np.argsort(s)
    s, y, w = s[order], y[order], w[order]
    # rank-based with ties: cumulative negative weight below each positive
    neg_w = np.where(~y, w, 0.0)
    cum_neg = np.cumsum(neg_w) - neg_w
    # tie correction
    df = pd.DataFrame({"s": s, "neg": neg_w})
    tie_neg = df.groupby("s")["neg"].transform("sum").to_numpy()
    first_cum = pd.Series(cum_neg).groupby(s).transform("min").to_numpy()
    below = first_cum + 0.5 * tie_neg
    pos = y
    return float(np.sum(w[pos] * below[pos]) / (np.sum(w[pos]) * np.sum(neg_w)))


def metrics(df: pd.DataFrame, ref: str, weight: str | None) -> dict:
    w = df[weight].to_numpy() if weight else np.ones(len(df))
    y = df[ref].to_numpy(bool)
    res = {}
    for sysname, pred, score in [("EN", "EN_pred", "EN_score"), ("AR", "AR_pred", "AR_score"),
                                 ("UNION", "UNION_pred", "UNION_score"), ("ROUTED", "ROUTED_pred", "ROUTED_score")]:
        p = df[pred].to_numpy(bool)
        res[f"{sysname}_recall"] = np.sum(w * (p & y)) / np.sum(w * y) if np.sum(w * y) else np.nan
        res[f"{sysname}_fpr"] = np.sum(w * (p & ~y)) / np.sum(w * ~y) if np.sum(w * ~y) else np.nan
        res[f"{sysname}_auc"] = _auc(y, df[score].to_numpy(), w)
    res["n"] = len(df)
    res["n_pos"] = int(y.sum())
    return res


def evaluate(ref_name: str, df: pd.DataFrame, ref: str, weight: str | None, strata: str, B: int = 2000, seed: int = 0):
    rng = np.random.default_rng(seed)
    rows = []
    for g in GROUPS + ["All"]:
        d = df if g == "All" else df[df["lang_group"] == g]
        if len(d) == 0:
            continue
        point = metrics(d, ref, weight)
        boots = []
        for _ in range(B):
            parts = [x.iloc[rng.integers(0, len(x), len(x))] for _, x in d.groupby(strata)]
            boots.append(metrics(pd.concat(parts), ref, weight))
        bdf = pd.DataFrame(boots)
        for k, v in point.items():
            if k in ("n", "n_pos"):
                continue
            rows.append(dict(reference=ref_name, lang_group=g, metric=k, estimate=v,
                             ci_low=bdf[k].quantile(.025), ci_high=bdf[k].quantile(.975),
                             n=point["n"], n_pos=point["n_pos"]))
    # Hypothesis: recall on Mixed/Arabizi is lower than on each monolingual group (bootstrap of difference)
    tests = []
    for sysname in ["EN", "AR", "UNION", "ROUTED"]:
        for mono in ["English", "Arabic"]:
            a, b = df[df["lang_group"] == "Mixed/Arabizi"], df[df["lang_group"] == mono]
            if len(a) == 0 or len(b) == 0:
                continue
            diffs = []
            for _ in range(B):
                aa = pd.concat([x.iloc[rng.integers(0, len(x), len(x))] for _, x in a.groupby(strata)])
                bb = pd.concat([x.iloc[rng.integers(0, len(x), len(x))] for _, x in b.groupby(strata)])
                diffs.append(metrics(aa, ref, weight)[f"{sysname}_recall"] - metrics(bb, ref, weight)[f"{sysname}_recall"])
            diffs = np.asarray(diffs)
            est = metrics(a, ref, weight)[f"{sysname}_recall"] - metrics(b, ref, weight)[f"{sysname}_recall"]
            tests.append(dict(reference=ref_name, system=sysname, comparison=f"Mixed/Arabizi minus {mono}",
                              recall_diff=est, ci_low=np.nanquantile(diffs, .025), ci_high=np.nanquantile(diffs, .975),
                              p_one_sided_mixed_lower=float(np.nanmean(diffs >= 0))))
    return pd.DataFrame(rows), pd.DataFrame(tests)


def main(device: str = "cpu"):
    if not run_models(device):
        return
    samp = pd.read_parquet(PROCESSED / "llm_sample.parquet")
    sc = pd.read_parquet(CACHE / "model_scores.parquet")
    df = samp.merge(sc, on="sample_id")
    ar_share = df["n_ar"] / df["n_lang"].clip(lower=1)
    df["UNION_pred"] = df["EN_pred"] | df["AR_pred"]
    df["UNION_score"] = np.maximum(df["EN_score"], df["AR_score"])
    df["ROUTED_pred"] = np.where(ar_share >= 0.5, df["AR_pred"], df["EN_pred"])
    df["ROUTED_score"] = np.where(ar_share >= 0.5, df["AR_score"], df["EN_score"])
    all_rows, all_tests = [], []

    silver_path = PROCESSED / "llm_labels.parquet"
    if silver_path.exists():
        lab = pd.read_parquet(silver_path)
        from .llm_label import PRIMARY_MODEL
        model = PRIMARY_MODEL if PRIMARY_MODEL in set(lab["model"]) else lab["model"].value_counts().idxmax()
        lab = lab[lab["model"] == model]
        s = df.merge(lab[["sample_id", "llm_label"]], on="sample_id")
        s["distress"] = s["llm_label"].isin(["loneliness", "other_distress"])
        r, t = evaluate(f"silver (LLM-assisted: {model}), weighted", s, "distress", "weight", "stratum")
        all_rows.append(r); all_tests.append(t)

    gold_path = PROCESSED / "gold_labels.parquet"
    if gold_path.exists():
        gl = pd.read_parquet(gold_path)
        g = df.merge(gl[["sample_id", "gold_label"]], on="sample_id")
        g["distress"] = g["gold_label"].isin(["loneliness", "other_distress"])
        r, t = evaluate("gold (manual), weighted", g, "distress", "gold_weight", "stratum")
        all_rows.append(r); all_tests.append(t)

    if not all_rows:
        print("No reference labels yet (need LLM labels and/or gold labels).")
        return
    pd.concat(all_rows).to_csv(TABLES / "model_gap_metrics.csv", index=False, float_format="%.4f")
    pd.concat(all_tests).to_csv(TABLES / "model_gap_tests.csv", index=False, float_format="%.4f")
    print(pd.concat(all_tests).to_string())


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="cpu")
    main(ap.parse_args().device)
