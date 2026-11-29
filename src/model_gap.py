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


SYSTEMS = ["EN", "AR", "UNION", "ROUTED"]


def _metrics_arr(y, w, P, S) -> dict:
    """y: bool labels, w: weights, P/S: dicts system -> predictions / scores (numpy arrays)."""
    from sklearn.metrics import roc_auc_score
    res = {}
    wy, wn = np.sum(w * y), np.sum(w * ~y)
    for s in SYSTEMS:
        p = P[s]
        res[f"{s}_recall"] = np.sum(w * (p & y)) / wy if wy else np.nan
        res[f"{s}_fpr"] = np.sum(w * (p & ~y)) / wn if wn else np.nan
        res[f"{s}_auc"] = roc_auc_score(y, S[s], sample_weight=w) if (wy and wn) else np.nan
    return res


def evaluate(ref_name: str, df: pd.DataFrame, ref: str, weight: str | None, strata: str, B: int = 1000, seed: int = 0):
    """Per language group: point estimates + stratified-bootstrap CIs; and the test that recall on
    Mixed/Arabizi posts is lower than on each monolingual group (independent bootstraps per group)."""
    rng = np.random.default_rng(seed)
    rows, boot_recall = [], {}
    for g in GROUPS + ["All"]:
        d = (df if g == "All" else df[df["lang_group"] == g]).reset_index(drop=True)
        if len(d) == 0:
            continue
        y = d[ref].to_numpy(bool)
        w = d[weight].to_numpy(float) if weight else np.ones(len(d))
        P = {s: d[f"{s}_pred"].to_numpy(bool) for s in SYSTEMS}
        S = {s: d[f"{s}_score"].to_numpy(float) for s in SYSTEMS}
        point = _metrics_arr(y, w, P, S)
        groups = [np.flatnonzero(d[strata].to_numpy() == st) for st in pd.unique(d[strata])]
        boots = []
        for _ in range(B):
            idx = np.concatenate([gi[rng.integers(0, len(gi), len(gi))] for gi in groups])
            boots.append(_metrics_arr(y[idx], w[idx], {s: P[s][idx] for s in SYSTEMS}, {s: S[s][idx] for s in SYSTEMS}))
        bdf = pd.DataFrame(boots)
        boot_recall[g] = bdf
        for k, v in point.items():
            rows.append(dict(reference=ref_name, lang_group=g, metric=k, estimate=v,
                             ci_low=bdf[k].quantile(.025), ci_high=bdf[k].quantile(.975),
                             n=len(d), n_pos=int(y.sum())))
    point_df = pd.DataFrame(rows)
    tests = []
    for s in SYSTEMS:
        for mono in ["English", "Arabic"]:
            if "Mixed/Arabizi" not in boot_recall or mono not in boot_recall:
                continue
            k = f"{s}_recall"
            diffs = (boot_recall["Mixed/Arabizi"][k] - boot_recall[mono][k]).to_numpy()
            est = (point_df.query("lang_group == 'Mixed/Arabizi' and metric == @k")["estimate"].iloc[0]
                   - point_df.query("lang_group == @mono and metric == @k")["estimate"].iloc[0])
            tests.append(dict(reference=ref_name, system=s, comparison=f"Mixed/Arabizi minus {mono}",
                              recall_diff=est, ci_low=np.nanquantile(diffs, .025), ci_high=np.nanquantile(diffs, .975),
                              p_one_sided_mixed_lower=float(np.nanmean(diffs >= 0))))
    return point_df, pd.DataFrame(tests)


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
        for name, w in [("unweighted", None), ("weighted", "weight")]:
            r, t = evaluate(f"silver (LLM-assisted), {name}", s, "distress", w, "stratum")
            all_rows.append(r); all_tests.append(t)

    from . import analysis
    analysis.gold_level()          # (re)writes gold_labels.parquet from the manual sheet, if there are labels
    gold_path = PROCESSED / "gold_labels.parquet"
    if gold_path.exists():
        gl = pd.read_parquet(gold_path)
        # weights recomputed from the posts actually labelled (written by analysis.gold_level)
        g = df.drop(columns=["gold_weight"], errors="ignore").merge(
            gl[["sample_id", "gold_label", "gold_weight"]], on="sample_id")
        g["distress"] = g["gold_label"].isin(["loneliness", "other_distress"])
        # unweighted = recall over the labelled distress posts (primary for this test: with 200 posts,
        # a single no-lexicon-hit post can carry a weight > 1,000); weighted = corpus-representative
        for name, w in [("unweighted", None), ("weighted", "gold_weight")]:
            r, t = evaluate(f"gold (manual), {name}", g, "distress", w, "stratum")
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
