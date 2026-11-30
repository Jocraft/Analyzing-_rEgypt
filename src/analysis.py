"""Stage 6: the analysis. Every number in the README comes from a table this script writes.

Layers (each runs only if its inputs exist):
  A. corpus level, lexicon-defined groups (all 30k text posts; author-cluster bootstrap)
  B. LLM-labelled sample (LLM-assisted labels), weighted to the corpus (stratified bootstrap)
  C. gold labels (the author's 200 manual labels): agreement with the LLM, lexicon precision
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd

from .paths import LABELING, PROCESSED, TABLES
from .stats import adjusted_logit, group_means, kappa_ci, wilson

CS_METRICS = {"mixed_any": "mixes >= 2 of {EN, AR, AZ} (>= 1 token each)",
              "mixed_2tok": "mixes >= 2 languages (>= 2 tokens each)",
              "has_ar": "contains Arabic script", "has_az": "contains Arabizi (noisy, see validation)",
              "switch_per100": "switch points per 100 language tokens"}
LABEL_ORDER = ["loneliness", "other_distress", "neither"]


def _save(df: pd.DataFrame, name: str):
    df.to_csv(TABLES / name, index=False, float_format="%.4f")


def corpus_level():
    sub = pd.read_parquet(PROCESSED / "submissions_tagged.parquet")
    c = sub[sub["in_corpus"]].copy()
    c["lex_group"] = np.select([c["lex_L_core"], c["lex_D_core"]], ["loneliness_lexicon", "distress_lexicon"], "other")
    c["cluster"] = c["author_hash"]
    rows = []
    for m in CS_METRICS:
        r = group_means(c[m].astype(float), c["lex_group"], clusters=c["cluster"], ref="other", B=1000)
        r.insert(0, "metric", m)
        rows.append(r)
    _save(pd.concat(rows), "A_cs_by_lexicon_group.csv")

    # Length-adjusted odds ratios: is a lexicon-flagged post more likely to mix languages,
    # holding length (log #language tokens) and year fixed?
    covars = pd.DataFrame({"log_len": np.log(c["n_lang"]),
                           **{f"y{y}": (c["year"] == y).astype(float) for y in sorted(c["year"].unique())[1:]}})
    adj = []
    for grp in ["loneliness_lexicon", "distress_lexicon"]:
        sel = c["lex_group"].isin([grp, "other"]).to_numpy()
        for m in ["mixed_any", "mixed_2tok", "has_ar", "has_az"]:
            r = adjusted_logit(c.loc[sel, m], (c.loc[sel, "lex_group"] == grp), covars[sel],
                               clusters=c.loc[sel, "cluster"].to_numpy(), B=300)
            adj.append(dict(group=grp, metric=m, **r))
    _save(pd.DataFrame(adj), "A_cs_adjusted_odds_ratios.csv")

    # Length-stratified view (quartiles of post length).
    c["len_q"] = pd.qcut(c["n_lang"], 4, labels=["Q1 (shortest)", "Q2", "Q3", "Q4 (longest)"])
    strat = (c.groupby(["len_q", "lex_group"], observed=True)
             .agg(n=("mixed_any", "size"), mixed_any=("mixed_any", "mean"), has_ar=("has_ar", "mean"),
                  has_az=("has_az", "mean"), median_len=("n_lang", "median")).reset_index())
    _save(strat, "A_cs_by_length_quartile.csv")

    # Length and language-group profile of each lexicon group.
    prof = (c.groupby("lex_group").agg(n=("n_lang", "size"), median_len=("n_lang", "median"),
                                       share_english=("lang_group", lambda s: (s == "English").mean()),
                                       share_arabic=("lang_group", lambda s: (s == "Arabic").mean()),
                                       share_mixed=("lang_group", lambda s: (s == "Mixed/Arabizi").mean()))
            .reset_index())
    _save(prof, "A_lexicon_group_profile.csv")

    # Yearly share of lexicon-flagged posts (Wilson CIs).
    yr = []
    for y, d in c.groupby("year"):
        for col, lab in [("lex_L_core", "loneliness_lexicon"), ("lex_D_core", "distress_lexicon")]:
            k, n = int(d[col].sum()), len(d)
            lo, hi = wilson(k, n)
            yr.append(dict(year=int(y), group=lab, k=k, n=n, share=k / n, ci_low=lo, ci_high=hi))
        k, n = int(d["mixed_any"].sum()), len(d)
        lo, hi = wilson(k, n)
        yr.append(dict(year=int(y), group="mixed_any (all posts)", k=k, n=n, share=k / n, ci_low=lo, ci_high=hi))
    _save(pd.DataFrame(yr), "A_yearly_shares.csv")

    # Yearly language profile of the whole corpus (deterministic tagger output, no labels).
    yl = []
    for y, d in c.groupby("year"):
        row = dict(year=int(y), n=len(d))
        for m in ["has_ar", "mixed_any", "has_az"]:
            k = int(d[m].sum())
            lo, hi = wilson(k, len(d))
            row.update({m: k / len(d), f"{m}_ci_low": lo, f"{m}_ci_high": hi})
        yl.append(row)
    _save(pd.DataFrame(yl), "A_yearly_language.csv")

    # Comments (descriptive robustness check, lexicon-defined; lexicon precision NOT validated on comments).
    ct = pd.read_parquet(PROCESSED / "comments_tagged.parquet")
    ct = ct[ct["in_corpus"]].copy()
    ct["lex_group"] = np.select([ct["lex_L_core"], ct["lex_D_core"]], ["loneliness_lexicon", "distress_lexicon"], "other")
    rows = []
    for m in ["mixed_any", "mixed_2tok", "has_ar", "has_az"]:
        r = group_means(ct[m].astype(float), ct["lex_group"], clusters=ct["author_hash"], ref="other", B=300)
        r.insert(0, "metric", m)
        rows.append(r)
    _save(pd.concat(rows), "A_comments_cs_by_lexicon_group.csv")
    print("A done")


def load_silver(model: str | None = None):
    p = PROCESSED / "llm_labels.parquet"
    if not p.exists():
        return None
    lab = pd.read_parquet(p)
    from .llm_label import PRIMARY_MODEL
    if model is None:
        model = PRIMARY_MODEL if PRIMARY_MODEL in set(lab["model"]) else lab["model"].value_counts().idxmax()
    if model not in set(lab["model"]):
        return None
    samp = pd.read_parquet(PROCESSED / "llm_sample.parquet")
    s = samp.merge(lab[lab["model"] == model][["sample_id", "llm_label", "llm_themes", "llm_conf"]], on="sample_id")
    s["label2"] = np.where(s["llm_label"] == "neither", "neither", "distress")   # loneliness OR other distress
    # A labeller that only covered wave 1 must use the wave-1 design weights.
    if "wave" in s.columns and (s["wave"] == 1).all() and (samp["wave"] == 2).any():
        s["weight"] = s["weight_w1"]
        s.attrs["waves"] = "wave 1 only"
    else:
        s.attrs["waves"] = "all waves" if "wave" in s.columns else "wave 1"
    s.attrs["model"] = model
    return s


def _year_covars(s: pd.DataFrame) -> pd.DataFrame:
    """log length + year fixed effects (years before 2017 pooled; 2023 is the reference)."""
    yb = s["year"].clip(lower=2016)
    years = sorted(yb.unique())
    cov = {"log_len": np.log(s["n_lang"].to_numpy())}
    for y in years[:-1]:
        cov[f"y{y}"] = (yb == y).astype(float).to_numpy()
    return pd.DataFrame(cov, index=s.index)


def _cs_table(s: pd.DataFrame, label_col: str, population: str, labeller: str) -> pd.DataFrame:
    rows = []
    for m in CS_METRICS:
        r = group_means(s[m].astype(float), s[label_col], weights=s["weight"], strata=s["stratum"],
                        ref="neither", B=1000)
        r.insert(0, "metric", m)
        rows.append(r)
    out = pd.concat(rows)
    out.insert(0, "population", population)
    out.insert(0, "labeller", labeller)
    return out


def sample_level():
    from .llm_label import PRIMARY_MODEL, SECOND_MODEL
    s = load_silver()
    if s is None:
        print("B skipped: no LLM labels yet")
        return
    model = s.attrs["model"]
    meta = dict(primary_model=model, n_labelled=int(len(s)),
                note="LLM-assisted labels; estimates weighted to the corpus with the sampling weights")

    # Weighted prevalence of each label overall and by language group.
    prev = []
    for g, d in [("All", s)] + list(s.groupby("lang_group")):
        for lab in LABEL_ORDER:
            r = group_means((d["llm_label"] == lab).astype(float), np.repeat("x", len(d)), weights=d["weight"],
                            strata=d["stratum"], B=1000)
            prev.append(dict(lang_group=g, label=lab, n=len(d), share=r["mean"].iloc[0],
                             ci_low=r["ci_low"].iloc[0], ci_high=r["ci_high"].iloc[0]))
    _save(pd.DataFrame(prev), "B_label_prevalence_by_language.csv")

    # Prevalence by period (domain estimation with the sampling weights): did the share change around 2020?
    per = s.assign(period=pd.cut(s["year"], [0, 2019, 2021, 2100], labels=["2008-2019", "2020-2021", "2022-2023"]).astype(str))
    pr = []
    for lab in ["loneliness", "other_distress"]:
        r = group_means((per["llm_label"] == lab).astype(float), per["period"], weights=per["weight"],
                        strata=per["stratum"], ref="2008-2019", B=1000)
        r.insert(0, "label", lab)
        pr.append(r)
    _save(pd.concat(pr), "B_prevalence_by_period.csv")
    # Two checks on the period differences: (a) posts captured before moderators removed them (only possible in
    # later years) vs kept posts; (b) the same split within language groups.
    sub_rm = pd.read_parquet(PROCESSED / "submissions_tagged.parquet", columns=["removed_by_category"])
    per["removed"] = sub_rm.loc[per["doc"], "removed_by_category"].notna().to_numpy()
    per["distress"] = (per["label2"] == "distress").astype(float)
    chk = []
    for (p, rm), d in per.groupby(["period", "removed"]):
        chk.append(dict(check="removed vs kept", period=p, group="removed (text captured)" if rm else "kept", n=len(d),
                        distress_share=float((d["weight"] * d["distress"]).sum() / d["weight"].sum())))
    for (p, g), d in per.groupby(["period", "lang_group"]):
        chk.append(dict(check="by language group", period=p, group=g, n=len(d),
                        distress_share=float((d["weight"] * d["distress"]).sum() / d["weight"].sum())))
    _save(pd.DataFrame(chk), "B_period_checks.csv")

    # Code-switching by label: 3-way and binary (distress = loneliness or other distress), for both
    # labellers, in (i) all text posts and (ii) posts containing loneliness/distress vocabulary
    # (lexicon core or broad hit at sampling time; smaller weights, so tighter intervals).
    tabs = []
    for lbl_model in [PRIMARY_MODEL, SECOND_MODEL]:
        sm = s if lbl_model == model else load_silver(lbl_model)
        if sm is None:
            continue
        short = "primary" if lbl_model == PRIMARY_MODEL else "second"
        for pop, d in [("all text posts", sm), ("posts with distress vocabulary", sm[sm["lex_status"] != "no_hit"])]:
            tabs.append(_cs_table(d, "llm_label", pop, short))
            tabs.append(_cs_table(d, "label2", pop, short))
    # the "neither" rows are identical in the 3-way and binary tables; keep one copy
    cs = pd.concat(tabs).drop_duplicates(subset=["labeller", "population", "metric", "group"])
    _save(cs, "B_cs_by_llm_label.csv")

    # What the mixing consists of: among posts that mix languages, share containing Arabic script / Arabizi.
    comp = []
    for lab in ["distress", "neither"]:
        d = s[(s["label2"] == lab) & s["mixed_any"]]
        for m in ["has_ar", "has_az"]:
            r = group_means(d[m].astype(float), np.repeat("x", len(d)), weights=d["weight"], strata=d["stratum"], B=1000)
            comp.append(dict(group=lab, among="posts that mix languages", metric=m, n=len(d), share=r["mean"].iloc[0],
                             ci_low=r["ci_low"].iloc[0], ci_high=r["ci_high"].iloc[0]))
    _save(pd.DataFrame(comp), "B_mixed_composition.csv")

    covars = _year_covars(s)
    adj = []
    for lab, col in [("loneliness", "llm_label"), ("other_distress", "llm_label"), ("distress", "label2")]:
        sel = s[col].isin([lab, "neither"]).to_numpy()
        for m in ["mixed_any", "mixed_2tok", "has_ar", "has_az"]:
            r = adjusted_logit(s.loc[sel, m], s.loc[sel, col] == lab, covars[sel],
                               weights=s.loc[sel, "weight"], strata=s.loc[sel, "stratum"].to_numpy(), B=300)
            adj.append(dict(group=lab, metric=m, covariates="log length, year fixed effects", **r))
    _save(pd.DataFrame(adj), "B_cs_adjusted_odds_ratios.csv")

    # Robustness 1: posts on which both LLM labellers agree (distress vs neither), wave 1, wave-1 weights.
    s2 = load_silver(SECOND_MODEL)
    if s2 is not None:
        j = s[s["wave"] == 1].merge(s2[["sample_id", "label2"]].rename(columns={"label2": "l2b"}), on="sample_id")
        j["weight"] = j["weight_w1"]
        agree = j[j["label2"] == j["l2b"]]
        rob = _cs_table(agree, "label2", "wave-1 posts where both LLMs agree", "consensus")
        rob["n_wave1"], rob["n_agree"] = len(j), len(agree)
        _save(rob, "B_robust_consensus.csv")

    # Lexicon (version used to draw the sample) as a detector, against LLM labels (weighted).
    s["distress"] = s["label2"] == "distress"
    det = []
    for name, pred, ref in [("loneliness core lexicon vs LLM loneliness", s["lex_status"] == "L_core", s["llm_label"] == "loneliness"),
                            ("any core lexicon vs LLM distress (either)", s["lex_status"].isin(["L_core", "D_core"]), s["distress"]),
                            ("core+broad lexicon vs LLM distress (either)", s["lex_status"] != "no_hit", s["distress"])]:
        w = s["weight"]
        tp, fp, fn = (w * (pred & ref)).sum(), (w * (pred & ~ref)).sum(), (w * (~pred & ref)).sum()
        det.append(dict(detector=name, lexicon_version="v1 (sampling)", precision=tp / (tp + fp),
                        recall=tp / (tp + fn), n=len(s)))
    _save(pd.DataFrame(det), "B_lexicon_vs_llm.csv")
    # unweighted precision of each sampling stratum (share labelled loneliness / distress)
    strat = (s.groupby(["lex_status", "lang_group"])
             .agg(n=("llm_label", "size"), share_loneliness=("llm_label", lambda x: (x == "loneliness").mean()),
                  share_other_distress=("llm_label", lambda x: (x == "other_distress").mean()),
                  share_neither=("llm_label", lambda x: (x == "neither").mean()))
             .reset_index())
    _save(strat, "B_labels_by_stratum.csv")

    # Agreement between the two LLM labellers.
    s2 = load_silver(SECOND_MODEL)
    if s2 is not None:
        j = s[["sample_id", "llm_label", "lang_group"]].merge(
            s2[["sample_id", "llm_label"]].rename(columns={"llm_label": "l2"}), on="sample_id")
        bin_ = lambda x: np.where(x == "neither", "neither", "distress")
        meta["second_model"] = SECOND_MODEL
        meta["llm_llm_kappa_3class"] = kappa_ci(j["llm_label"], j["l2"], LABEL_ORDER)
        meta["llm_llm_kappa_binary"] = kappa_ci(bin_(j["llm_label"]), bin_(j["l2"]))
        meta["llm_llm_kappa_by_language_group"] = {g: kappa_ci(d["llm_label"], d["l2"], LABEL_ORDER)
                                                   for g, d in j.groupby("lang_group")}
        meta["llm_llm_confusion_primary_rows"] = pd.crosstab(j["llm_label"], j["l2"]).to_dict(orient="index")
        meta["label_counts"] = {"primary": s["llm_label"].value_counts().to_dict(),
                                "second": s2["llm_label"].value_counts().to_dict()}

    # Themes among loneliness and other-distress posts (LLM-assisted, unvalidated).
    th = []
    for lab in ["loneliness", "other_distress"]:
        d = s[s["llm_label"] == lab]
        if len(d) == 0:
            continue
        allth = sorted({t for x in d["llm_themes"] for t in x.split("|") if t})
        for t in allth:
            has = d["llm_themes"].str.split("|").apply(lambda x: t in x).astype(float)
            r = group_means(has, np.repeat("x", len(d)), weights=d["weight"], strata=d["stratum"], B=1000)
            th.append(dict(label=lab, theme=t, n_posts=len(d), n_with_theme=int(has.sum()),
                           share=r["mean"].iloc[0], ci_low=r["ci_low"].iloc[0], ci_high=r["ci_high"].iloc[0]))
    _save(pd.DataFrame(th), "B_themes.csv")
    (TABLES / "B_meta.json").write_text(json.dumps(meta, indent=2, default=float), encoding="utf-8")
    print("B done")


def _llm_error_analysis(j: pd.DataFrame, s: pd.DataFrame, B: int = 1000, seed: int = 0):
    """How the LLM errs against the manual labels, by language, and what that does to the Arabic-script result.

    1. Miss rate (LLM 'neither' when the author labelled distress) and false-alarm rate (LLM distress when the
       author labelled 'neither'), by language group and by whether the post contains Arabic script.
    2. Calibrated distress prevalence among posts with / without Arabic script (two-phase estimator below)
       (true = (observed - FPR) / (1 - FNR - FPR), rates estimated on the manual labels with +0.5 smoothing),
       and the implied odds ratio, with a bootstrap over both the manual labels and the LLM-labelled sample.
    """
    j = j.merge(s[["sample_id", "has_ar"]], on="sample_id", how="left") if "has_ar" not in j.columns else j
    j = j.assign(gd=j["gold_label"] != "neither", ld=j["llm_label"] != "neither")
    rows = []
    for col, groups in [("lang_group", ["English", "Arabic", "Mixed/Arabizi"]), ("has_ar", [False, True])]:
        for gv in groups:
            d = j[j[col] == gv]
            gd, gn = d[d["gd"]], d[~d["gd"]]
            rows.append(dict(by=col, group=str(gv), n=len(d), n_gold_distress=len(gd), n_gold_neither=len(gn),
                             missed=int((~gd["ld"]).sum()), false_alarms=int(gn["ld"].sum()),
                             miss_rate=float((~gd["ld"]).mean()) if len(gd) else np.nan,
                             false_alarm_rate=float(gn["ld"].mean()) if len(gn) else np.nan))
    _save(pd.DataFrame(rows), "C_llm_error_rates.csv")

    # Two-phase (validation-subsample) calibration: within each cell (LLM label x contains Arabic script) the
    # manual labels give the weighted probability that a post is truly distress; applying those to the shares
    # of LLM labels in the full weighted sample gives calibrated prevalences. Unlike inverting error rates,
    # this cannot leave [0, 1]. (An earlier version inverted error rates and became unstable with 200 labels.)
    s = s.assign(ld=s["llm_label"] != "neither")
    if "gold_weight" not in j.columns:
        raise RuntimeError("gold weights missing")
    rng = np.random.default_rng(seed)

    def calibrated(sil, gold):
        res = {}
        for has in (True, False):
            x = sil[sil["has_ar"] == has]
            p_ld = float((x["weight"] * x["ld"]).sum() / x["weight"].sum())
            pv = {}
            for ld in (True, False):
                gg = gold[(gold["has_ar"] == has) & (gold["ld"] == ld)]
                pv[ld] = float((gg["gold_weight"] * gg["gd"]).sum() / gg["gold_weight"].sum()) if len(gg) else np.nan
            res[has] = (p_ld * pv[True] + (1 - p_ld) * pv[False], p_ld)
        ta, tn = res[True][0], res[False][0]
        return dict(observed_with_ar=res[True][1], observed_without_ar=res[False][1],
                    calibrated_with_ar=ta, calibrated_without_ar=tn, difference=ta - tn)

    def rs(df, by):
        return pd.concat([d.sample(len(d), replace=True, random_state=int(rng.integers(1 << 31))) for _, d in df.groupby(by)])

    point = calibrated(s, j)
    boot = pd.DataFrame([calibrated(rs(s, "stratum"), rs(j, "stratum")) for _ in range(B)])
    out = {k: dict(estimate=v, ci95=[float(boot[k].quantile(.025)), float(boot[k].quantile(.975))]) for k, v in point.items()}
    out["share_bootstrap_difference_above_0"] = float((boot["difference"] > 0).mean())
    out["method"] = ("two-phase calibration: P(manual distress | LLM label, contains Arabic script) from the manual labels "
                     "(design-weighted), applied to the weighted LLM-labelled sample; stratified bootstrap of both")
    out["note"] = "distress = loneliness or other distress; prevalence = share of r/Egypt text posts"
    (TABLES / "C_corrected_arabic.json").write_text(json.dumps(out, indent=2), encoding="utf-8")


def gold_level():
    sheet = LABELING / "manual_labels_200_filled.csv"
    if not sheet.exists():
        sheet = LABELING / "manual_labels_200.csv"
    if not sheet.exists():
        print("C skipped: no manual sheet")
        return
    m = pd.read_csv(sheet, encoding="utf-8-sig", keep_default_na=False)
    norm = {"l": "loneliness", "1": "loneliness", "loneliness": "loneliness",
            "d": "other_distress", "2": "other_distress", "other_distress": "other_distress", "other distress": "other_distress",
            "n": "neither", "3": "neither", "neither": "neither"}
    m["gold_label"] = m["label"].astype(str).str.strip().str.lower().map(norm)
    m = m[m["gold_label"].notna()]
    if len(m) < 20:
        print(f"C skipped: only {len(m)} manual labels so far")
        return
    key = pd.read_parquet(LABELING / "manual_key.parquet")
    g = m.merge(key, on="item")
    samp = pd.read_parquet(PROCESSED / "llm_sample.parquet")
    g = g.merge(samp[["sample_id", "lang_group", "lex_status", "stratum"] + list(CS_METRICS)], on="sample_id")
    # Weights from the posts actually labelled (a partial gold set is fine): N_stratum / n_labelled_in_stratum.
    des = pd.read_csv(TABLES / "sample_design.csv")
    N_pop = dict(zip(des["lex_status"] + "|" + des["lang_group"], des["N_population"]))
    g["gold_weight"] = g["stratum"].map(N_pop) / g["stratum"].map(g["stratum"].value_counts())
    g[["sample_id", "gold_label", "unsure", "gold_weight"]].to_parquet(PROCESSED / "gold_labels.parquet", index=False)
    out = dict(n_gold=int(len(g)), n_gold_planned=200, n_unsure=int((g["unsure"].astype(str).str.strip() != "").sum()),
               gold_label_counts=g["gold_label"].value_counts().to_dict(),
               strata_without_labels=sorted(set(N_pop) - set(g["stratum"])))

    s = load_silver()
    if s is not None:
        j = g.merge(s[["sample_id", "llm_label"]], on="sample_id")
        bin_ = lambda x: np.where(x == "neither", "neither", "distress")
        out["llm_model"] = s.attrs["model"]
        out["kappa_3class"] = kappa_ci(j["gold_label"], j["llm_label"], LABEL_ORDER)
        out["kappa_binary_distress"] = kappa_ci(bin_(j["gold_label"]), bin_(j["llm_label"]))
        out["kappa_by_language_group"] = {grp: kappa_ci(d["gold_label"], d["llm_label"], LABEL_ORDER)
                                          for grp, d in j.groupby("lang_group")}
        out["confusion_gold_rows_llm_cols"] = pd.crosstab(j["gold_label"], j["llm_label"]).to_dict(orient="index")
        _llm_error_analysis(j, s)

    # Lexicon precision on gold (unweighted, within the sampled strata)
    lp = {}
    for ls in ["L_core", "D_core", "broad_only", "no_hit"]:
        d = g[g["lex_status"] == ls]
        if len(d):
            lp[ls] = dict(n=int(len(d)), share_loneliness=float((d["gold_label"] == "loneliness").mean()),
                          share_any_distress=float((d["gold_label"] != "neither").mean()))
    out["gold_label_share_by_lexicon_stratum"] = lp

    rows = []
    for mtr in CS_METRICS:
        r = group_means(g[mtr].astype(float), g["gold_label"], weights=g["gold_weight"], strata=g["stratum"],
                        ref="neither", B=1000)
        r.insert(0, "metric", mtr)
        rows.append(r)
    _save(pd.concat(rows), "C_cs_by_gold_label.csv")
    (TABLES / "C_gold_agreement.json").write_text(json.dumps(out, indent=2, default=float), encoding="utf-8")
    print("C done", json.dumps({k: out[k] for k in out if k.startswith("kappa")}, default=float)[:400])


def robustness_v2():
    """Prompt-v2 labels (stricter distress boundary + 'personal' flag), wave 1, wave-1 weights."""
    p = PROCESSED / "llm_labels_v2.parquet"
    s = load_silver()
    if s is None or not p.exists():
        print("v2 robustness skipped")
        return
    v2 = pd.read_parquet(p)
    j = s[s["wave"] == 1].merge(v2[["sample_id", "v2_label", "v2_personal"]], on="sample_id")
    if len(j) < 100:
        print("v2 robustness skipped: too few v2 labels")
        return
    j["weight"] = j["weight_w1"]
    j["v2_bin"] = np.where(j["v2_label"] == "neither", "neither", "distress")
    j["personal"] = np.where(j["v2_personal"], "personal", "not_personal")
    tabs = [_cs_table(j, "v2_bin", "wave-1 posts, strict labels (v2)", "v2 strict")]
    pers = j[j["v2_personal"]]
    tabs.append(_cs_table(pers, "v2_bin", "personal posts only, strict labels (v2)", "v2 strict"))
    neither = j[j["v2_bin"] == "neither"].copy()
    neither["personal_vs"] = np.where(neither["v2_personal"], "personal", "neither")   # ref = not personal
    t = _cs_table(neither, "personal_vs", "non-distress posts: personal vs not personal", "v2 strict")
    tabs.append(t)
    out = pd.concat(tabs)
    _save(out, "B_robust_v2.csv")
    bin_ = lambda x: np.where(x == "neither", "neither", "distress")
    meta = dict(n=int(len(j)), v2_label_counts=j["v2_label"].value_counts().to_dict(),
                share_personal=float(j["v2_personal"].mean()),
                kappa_v1_v2_binary=kappa_ci(bin_(j["llm_label"]), bin_(j["v2_label"])),
                kappa_v1_v2_3class=kappa_ci(j["llm_label"], j["v2_label"], LABEL_ORDER),
                v1_distress_relabelled_neither_by_language={g: float(((d["label2"] == "distress") & (d["v2_bin"] == "neither")).sum()
                                                                     / max(1, (d["label2"] == "distress").sum()))
                                                            for g, d in j.groupby("lang_group")})
    (TABLES / "B_robust_v2_meta.json").write_text(json.dumps(meta, indent=2, default=float), encoding="utf-8")
    print("v2 robustness done")


def community_level():
    """How does r/Egypt respond to loneliness / distress posts? Replies by other users (the poster's own
    replies, bots and removed/deleted comments excluded), weighted to the corpus, LLM-assisted labels."""
    s = load_silver()
    if s is None:
        print("community skipped: no LLM labels yet")
        return
    sub = pd.read_parquet(PROCESSED / "submissions_tagged.parquet", columns=["id", "author_hash"])
    s = s.assign(post_id=sub.loc[s["doc"], "id"].to_numpy(), post_author=sub.loc[s["doc"], "author_hash"].to_numpy())
    ct = pd.read_parquet(PROCESSED / "comments_tagged.parquet",
                         columns=["link_id", "author_hash", "has_ar", "has_az", "n_lang"])
    ct = ct[ct["link_id"].isin(set(s["post_id"]))]
    ct = ct.merge(s[["post_id", "post_author"]], left_on="link_id", right_on="post_id")
    ct = ct[(ct["author_hash"] != ct["post_author"]) | ct["author_hash"].isna()]
    per = ct.groupby("link_id").agg(n_replies=("n_lang", "size"))
    lang = ct[ct["n_lang"] >= 3].groupby("link_id").agg(reply_ar=("has_ar", "mean"), reply_az=("has_az", "mean"))
    s = s.merge(per, left_on="post_id", right_index=True, how="left").merge(lang, left_on="post_id", right_index=True, how="left")
    s["n_replies"] = s["n_replies"].fillna(0)
    s["no_replies"] = (s["n_replies"] == 0).astype(float)
    s["log_replies"] = np.log1p(s["n_replies"])
    rows = []
    for m, d in [("n_replies", s), ("no_replies", s), ("log_replies", s),
                 ("reply_ar", s[s["reply_ar"].notna()]), ("reply_az", s[s["reply_az"].notna()])]:
        r = group_means(d[m].astype(float), d["label2"], weights=d["weight"], strata=d["stratum"], ref="neither", B=1000)
        r.insert(0, "metric", m)
        r.insert(1, "posts", "all")
        rows.append(r)
    # language accommodation: Arabic-script replies to posts that do / do not contain Arabic script
    for has, name in [(True, "post contains Arabic script"), (False, "post has no Arabic script")]:
        d = s[(s["has_ar"] == has) & s["reply_ar"].notna()]
        r = group_means(d["reply_ar"].astype(float), d["label2"], weights=d["weight"], strata=d["stratum"], ref="neither", B=1000)
        r.insert(0, "metric", "reply_ar")
        r.insert(1, "posts", name)
        rows.append(r)
    _save(pd.concat(rows), "D_community_response.csv")
    print("community done")


def main():
    corpus_level()
    sample_level()
    robustness_v2()
    community_level()
    from .sentences import analyse as sentence_analyse
    sentence_analyse()
    gold_level()


if __name__ == "__main__":
    main()
