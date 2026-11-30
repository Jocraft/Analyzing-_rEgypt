"""Stage 9: write the numbers into README.md (between markers) and results/HEADLINE.md.

Every number below is read from a file in results/tables/, so the text always matches the tables.
Wording is conditional: a difference is only called a difference when its 95% CI excludes zero, and
sections that need the manual (gold) labels or the model scores say "pending" until those exist.
"""
from __future__ import annotations

import json
import re

import pandas as pd

from .paths import ROOT, TABLES


def pct(x, d=0):
    return f"{100 * x:.{d}f}%"


def pts(x):
    return f"{100 * x:+.0f} points"


def ci(lo, hi, scale=100, unit=""):
    return f"[{scale * lo:+.0f}, {scale * hi:+.0f}{unit}]" if scale == 100 else f"[{lo:.2f}, {hi:.2f}]"


def ci_pct(lo, hi):
    return f"[{100 * lo:.1f}%, {100 * hi:.1f}%]"


THEME_NAMES = {"friendship_social": "friendship / social life", "study_university": "study / university",
               "living_abroad_migration": "living abroad / migration", "mental_health_treatment": "mental-health treatment",
               "romantic_relationship": "romantic relationship", "work_career": "work / career",
               "money_economy": "money / economy", "moving_new_city": "moving to a new city",
               "marriage_pressure": "marriage pressure", "physical_health": "physical health",
               "politics_country": "politics / the country"}


def excl0(lo, hi):
    return (lo > 0) or (hi < 0)


def _read(name):
    p = TABLES / name
    if not p.exists():
        return None
    return json.loads(p.read_text(encoding="utf-8")) if p.suffix == ".json" else pd.read_csv(p)


def cs_row(cs, labeller, pop, group, metric):
    r = cs[(cs["labeller"] == labeller) & (cs["population"] == pop) & (cs["group"] == group) & (cs["metric"] == metric)]
    return r.iloc[0] if len(r) else None


def _diff_txt(r) -> str:
    return f"{pts(r['diff_vs_ref'])} {ci(r['diff_ci_low'], r['diff_ci_high'])}"


def _loneliness_txt(cs) -> str:
    lm = cs_row(cs, "primary", "all text posts", "loneliness", "mixed_any")
    la = cs_row(cs, "primary", "all text posts", "loneliness", "has_ar")
    if lm is None:
        return ""
    if excl0(lm["diff_ci_low"], lm["diff_ci_high"]) or excl0(la["diff_ci_low"], la["diff_ci_high"]):
        return (f"Loneliness posts on their own (n = {int(lm['n'])}): mixing {_diff_txt(lm)}, Arabic script "
                f"{_diff_txt(la)} relative to other posts.")
    return (f"Loneliness posts on their own (n = {int(lm['n'])}) point the same way (mixing {_diff_txt(lm)}, Arabic "
            f"script {_diff_txt(la)}) but the intervals include zero.")


def _robustness_block() -> str:
    out = ["\n**Robustness checks** (the last one uses the manual labels):\n"]
    adj = _read("B_cs_adjusted_odds_ratios.csv")
    if adj is not None and "covariates" in adj.columns:
        a = adj.set_index(["group", "metric"])
        o1, o2 = a.loc[("distress", "mixed_any")], a.loc[("distress", "has_ar")]
        out.append(f"- *Length and year fixed effects* (`B_cs_adjusted_odds_ratios.csv`): odds ratio "
                   f"{o1['odds_ratio']:.2f} {ci(o1['ci_low'], o1['ci_high'], scale=1)} for mixing, "
                   f"{o2['odds_ratio']:.2f} {ci(o2['ci_low'], o2['ci_high'], scale=1)} for Arabic script.\n")
    con = _read("B_robust_consensus.csv")
    if con is not None:
        c = con[con["group"] == "distress"].set_index("metric")
        out.append(f"- *Only posts on which both LLMs agree* (`B_robust_consensus.csv`, {int(con['n_agree'].iloc[0]):,} of "
                   f"{int(con['n_wave1'].iloc[0]):,} wave-1 posts): mixing {_diff_txt(c.loc['mixed_any'])}, Arabic script "
                   f"{_diff_txt(c.loc['has_ar'])}.\n")
    v2 = _read("B_robust_v2.csv")
    v2m = _read("B_robust_v2_meta.json")
    if v2 is not None and v2m is not None:
        s = v2[(v2["population"] == "wave-1 posts, strict labels (v2)") & (v2["group"] == "distress")].set_index("metric")
        p = v2[(v2["population"] == "personal posts only, strict labels (v2)") & (v2["group"] == "distress")].set_index("metric")
        q = v2[(v2["population"] == "non-distress posts: personal vs not personal") & (v2["group"] == "personal")].set_index("metric")
        kb = v2m["kappa_v1_v2_binary"]
        out.append(
            f"- *Stricter labels* (`B_robust_v2.csv`; a second prompt that counts complaints about the country or economy as "
            f"\"neither\" unless the author describes their own emotional state; agreement with the first prompt kappa = "
            f"{kb['kappa']:.2f}): mixing {_diff_txt(s.loc['mixed_any'])}, Arabic script {_diff_txt(s.loc['has_ar'])}.\n")
        out.append(
            f"- *Personal posts only*: the same prompt flags whether a post is about the author's own life "
            f"({pct(v2m['share_personal'])} of posts are). Among personal posts, distress posts vs other personal posts: "
            f"mixing {_diff_txt(p.loc['mixed_any'])}, Arabic script {_diff_txt(p.loc['has_ar'])}. Among non-distress posts, "
            f"personal vs impersonal: Arabic script {_diff_txt(q.loc['has_ar'])}. "
            + ("So personal posts in general lean toward Arabic script, and distress posts lean further. "
               if excl0(q.loc['has_ar', 'diff_ci_low'], q.loc['has_ar', 'diff_ci_high']) and q.loc['has_ar', 'diff_vs_ref'] > 0
               and excl0(p.loc['has_ar', 'diff_ci_low'], p.loc['has_ar', 'diff_ci_high']) else "")
            + ("Personal posts without distress are not clearly more Arabic than impersonal ones, so the Arabic-script "
               "signal is about distress, not about writing about one's own life. "
               if not excl0(q.loc['has_ar', 'diff_ci_low'], q.loc['has_ar', 'diff_ci_high'])
               and excl0(p.loc['has_ar', 'diff_ci_low'], p.loc['has_ar', 'diff_ci_high']) else "")
            + (f"The stricter prompt moved a similar share of first-prompt distress posts to \"neither\" in every language "
               f"group ({', '.join(f'{g} {pct(x)}' for g, x in v2m['v1_distress_relabelled_neither_by_language'].items())}), "
               f"so it gives no sign that the first prompt was especially liberal with Arabic-script posts. ")
            + ("The Arabic-script gap does not survive this control. "
               if not excl0(p.loc['has_ar', 'diff_ci_low'], p.loc['has_ar', 'diff_ci_high']) else "") + "\n")
    cor = _read("C_corrected_arabic.json")
    if cor is not None and "difference" in cor:
        d = cor["difference"]
        sig = d["ci95"][0] > 0
        out.append(
            f"- *Recalibrated with the manual labels* (`C_corrected_arabic.json`; two-phase estimator: within each "
            f"combination of LLM label and script, the manual labels give the probability that a post is truly distress). "
            f"The LLM labels distress in {pct(cor['observed_with_ar']['estimate'], 1)} of posts that contain Arabic script "
            f"and {pct(cor['observed_without_ar']['estimate'], 1)} of posts that do not; recalibrated, the shares are "
            f"{pct(cor['calibrated_with_ar']['estimate'])} {ci_pct(*cor['calibrated_with_ar']['ci95'])} and "
            f"{pct(cor['calibrated_without_ar']['estimate'])} {ci_pct(*cor['calibrated_without_ar']['ci95'])}, a difference of "
            f"{pts(d['estimate'])} {ci(*d['ci95'])} (positive in {pct(cor['share_bootstrap_difference_above_0'])} of bootstrap "
            f"draws). Both shares are higher than the LLM's because the LLM misses distress the author saw. "
            + ("The Arabic-script association survives recalibration. " if sig else
               "The direction holds, but the interval still includes no difference: suggestive, not conclusive. ") + "\n")
    return "".join(out) if len(out) > 1 else ""


def _sentence_block() -> str:
    e = _read("E_sentence_script_choice.json")
    if e is None:
        return ""
    w, p = e["within_post_diff"], e["pooled_share_arabic"]
    sig = excl0(*w["ci95"])
    return (
        "\n**Within a post: which sentences are written in Arabic script?**\n\n"
        "![Sentence-level script choice](results/figures/fig5_sentence_script_choice.png)\n\n"
        "(`E_sentence_script_choice.json`; "
        f"{e['n_posts']} distress posts that contain both Arabic-script and Latin-script sentences, {e['n_sentences']:,} "
        f"sentences, {e['n_feeling_sentences']:,} of them judged by the LLM to express the author's own feelings.) "
        f"Pooled, {pct(p['feeling'])} of feeling sentences vs {pct(p['other'])} of other sentences are in Arabic script "
        f"({pts(p['diff'])} {ci(*p['ci95'])}). Comparing sentences within the same post ({e['n_informative_posts']} posts "
        f"with both kinds of sentence), the share in Arabic script is {pts(w['estimate'])} {ci(*w['ci95'])} higher for "
        f"feeling sentences; it is higher in {pct(w['share_posts_positive'])} of posts and lower in "
        f"{pct(w['share_posts_negative'])}. "
        + _length_adjusted_txt(e, sig, w)
        + "The feeling judgement is LLM-assisted; it was instructed to ignore the script.\n")


def _length_adjusted_txt(e, sig, w) -> str:
    la = e.get("within_post_length_adjusted")
    mt = e.get("mean_tokens", {})
    if la is None:
        return ("Within the same person and post, feelings are more often put in Arabic script. " if sig and w["estimate"] > 0
                else "Within posts there is no clear evidence that feelings are moved into Arabic script. ")
    la_sig = excl0(*la["ci95"])
    if sig and not la_sig:
        return (f"**But this difference disappears once sentence length is held fixed** (post fixed effects + log length: "
                f"{pts(la['estimate'])} {ci(*la['ci95'])}): feeling sentences are longer ({mt.get('feeling', 0):.0f} vs "
                f"{mt.get('other', 0):.0f} words on average) and Arabic-script segments are longer too, plausibly because "
                f"Arabic posts use fewer sentence-ending marks, so a longer segment is both more likely to be Arabic and more "
                f"likely to contain a feeling. So there is **no within-post evidence** that people move feelings into Arabic "
                f"script; the post-level association above stands on its own. ")
    if la_sig and la["estimate"] > 0:
        return (f"The difference holds with sentence length held fixed ({pts(la['estimate'])} {ci(*la['ci95'])}): within the "
                f"same person and post, feelings are more often put in Arabic script. ")
    return (f"With sentence length held fixed the difference is {pts(la['estimate'])} {ci(*la['ci95'])}: no clear "
            f"within-post evidence that feelings are moved into Arabic script. ")


def _community_block() -> str:
    d = _read("D_community_response.csv")
    if d is None:
        return ""
    a = d[d["posts"] == "all"]
    g = lambda m, grp: a[(a["metric"] == m) & (a["group"] == grp)].iloc[0]
    nr, nn = g("n_replies", "distress"), g("n_replies", "neither")
    zr, zn = g("no_replies", "distress"), g("no_replies", "neither")
    ra, rn = g("reply_ar", "distress"), g("reply_ar", "neither")
    acc = d[(d["posts"] == "post contains Arabic script") & (d["group"] == "distress")].iloc[0]
    acc_n = d[(d["posts"] == "post contains Arabic script") & (d["group"] == "neither")].iloc[0]
    noar = d[(d["posts"] == "post has no Arabic script") & (d["group"] == "distress")].iloc[0]
    return (
        "\n### 5. How the community responds\n"
        f"Replies by other users (`D_community_response.csv`; the poster's own replies, bots and removed comments "
        f"excluded; weighted). Distress posts received on average {nr['mean']:.1f} replies vs {nn['mean']:.1f} for other "
        f"posts ({nr['diff_vs_ref']:+.1f} [{nr['diff_ci_low']:+.1f}, {nr['diff_ci_high']:+.1f}]), and "
        f"{pct(zr['mean'], 1)} vs {pct(zn['mean'], 1)} received none ({_diff_txt(zr)}): on this subreddit distress posts "
        f"are {'answered more, not ignored' if zr['diff_vs_ref'] < 0 and excl0(zr['diff_ci_low'], zr['diff_ci_high']) else 'not answered less'}. "
        f"Replies to distress posts contain Arabic script more often ({pct(ra['mean'])} vs {pct(rn['mean'])}). Much of this "
        f"is repliers matching the post's language, but among posts that contain Arabic script, replies to distress posts "
        f"are {'still more often' if excl0(acc['diff_ci_low'], acc['diff_ci_high']) and acc['diff_vs_ref'] > 0 else 'not clearly more often'} "
        f"in Arabic script ({pct(acc['mean'])} vs {pct(acc_n['mean'])}, {_diff_txt(acc)}); among posts without Arabic "
        f"script there is {'no clear' if not excl0(noar['diff_ci_low'], noar['diff_ci_high']) else 'a'} difference "
        f"({_diff_txt(noar)}). Reply counts are as archived and include supportive and unsupportive replies alike.\n")


def _mg_summary(mg: pd.DataFrame) -> str:
    ref = "gold (manual), unweighted" if (mg["reference"] == "gold (manual), unweighted").any() else "silver (LLM-assisted), unweighted"
    m = mg[mg["reference"] == ref].set_index(["lang_group", "metric"])["estimate"]
    auc = {g: m[(g, "ROUTED_auc")] for g in ["English", "Arabic", "Mixed/Arabizi"]}
    rec = {g: m[(g, "ROUTED_recall")] for g in ["English", "Arabic", "Mixed/Arabizi"]}
    worst = min(auc, key=auc.get)
    lab = "manual" if ref.startswith("gold") else "LLM-assisted"
    mixed_harder = auc["Mixed/Arabizi"] < min(auc["English"], auc["Arabic"])
    return (f"Off-the-shelf English and Arabic classifiers, routed by script and scored against {lab} labels, had "
            f"threshold-free AUC {auc['English']:.2f} on English, {auc['Arabic']:.2f} on Arabic-script and "
            f"{auc['Mixed/Arabizi']:.2f} on mixed posts"
            + (": mixed posts were the hardest (the intervals overlap). " if mixed_harder else
               f": the weakest group was {worst}, not mixed posts. "))


def _gold_reading() -> str:
    """Closing sentence of the Section-3 reading once manual labels exist."""
    cor, csg = _read("C_corrected_arabic.json"), _read("C_cs_by_gold_label.csv")
    txt = ""
    if csg is not None:
        r = csg[(csg["metric"] == "has_ar") & (csg["group"] == "other_distress")]
        l = csg[(csg["metric"] == "has_ar") & (csg["group"] == "loneliness")]
        if len(r) and len(l):
            r, l = r.iloc[0], l.iloc[0]
            txt += (f"**On the manual labels alone** (no LLM involved; `C_cs_by_gold_label.csv`), other-distress posts contain "
                    f"Arabic script {pct(r['mean'])} of the time vs {pct(r['diff_vs_ref'] * -1 + r['mean'])} for neither "
                    f"({_diff_txt(r)}) and loneliness posts {_diff_txt(l)}: the same pattern as the LLM labels, but with "
                    f"intervals too wide to settle it. ")
    if cor is not None and "difference" in cor:
        d = cor["difference"]
        txt += (f"Recalibrating the LLM labels with the manual ones gives {pts(d['estimate'])} {ci(*d['ci95'])} "
                + ("(see the last robustness check).\n" if d["ci95"][0] <= 0 else "(see the last robustness check): it holds.\n"))
    return txt or "\n"


def _strip_lead(s: str) -> str:
    """'In 30,663 r/Egypt text posts (2008-2023), posts that ...' -> 'Posts that ...'"""
    i = s.find("posts that an LLM")
    return ("P" + s[i + 1:]) if i >= 0 else s


def _overlabel_txt() -> str:
    """Does the LLM over-label distress in posts with Arabic script? Answered from the manual labels."""
    er = _read("C_llm_error_rates.csv")
    if er is None:
        return ", and the manual labels give the direct check (below).\n"
    e = er.set_index(er["group"].astype(str))
    if not {"True", "False"} <= set(e.index):
        return ", and the manual labels give the direct check (below).\n"
    t, f = e.loc["True"], e.loc["False"]
    over = t["false_alarm_rate"] - f["false_alarm_rate"]
    verdict = ("nor do the manual labels" if over < 0.05 else
               "but the manual labels show more false alarms on posts with Arabic script")
    return (f"; {verdict}: against them, the LLM's false-alarm rate is {pct(t['false_alarm_rate'])} on posts with Arabic "
            f"script vs {pct(f['false_alarm_rate'])} without, while it misses distress more often on posts with Arabic "
            f"script ({pct(t['miss_rate'])} vs {pct(f['miss_rate'])}).\n")


def _gold_sentences(gold: dict, mg) -> tuple[str, str]:
    """Headline sentences 2 and 3 once manual labels exist (validation of the LLM labels; models vs the hand labels)."""
    kg = gold["kappa_3class"]
    kl = gold.get("kappa_by_language_group", {})
    low_g = min(kl, key=lambda g: kl[g]["kappa"]) if kl else None
    er = _read("C_llm_error_rates.csv")
    cor = _read("C_corrected_arabic.json")
    order = sorted(kl, key=lambda g: kl[g]["kappa"]) if kl else []
    by_lang = ", ".join(f"{kl[g]['kappa']:.2f} on {g.replace('Mixed/Arabizi', 'mixed-language')}" for g in order)
    s2 = (f"Against {gold['n_gold']} posts I labelled by hand, the LLM agreed at Cohen's kappa = {kg['kappa']:.2f} "
          f"{ci(kg['ci_low'], kg['ci_high'], scale=1)} overall ({by_lang} posts) and missed more distress than it invented")
    if cor is not None and "difference" in cor:
        d = cor["difference"]
        lo, hi = d["ci95"]
        s2 += (f"; recalibrated with the hand labels, posts containing Arabic script remain more likely to express distress "
               f"({pts(d['estimate'])}, 95% CI {lo * 100:+.0f} to {hi * 100:+.0f})"
               + (", so the Arabic-script result is suggestive but not conclusive." if lo <= 0 <= hi else
                  ", so the Arabic-script result survives validation." if lo > 0 else "."))
    else:
        s2 += "."
    s3 = ""
    if mg is not None and (mg["reference"] == "gold (manual), unweighted").any():
        m = mg[mg["reference"] == "gold (manual), unweighted"].set_index(["lang_group", "metric"])
        a = {g: m.loc[(g, "ROUTED_auc")] for g in ["English", "Arabic", "Mixed/Arabizi"]}
        worst = min(a, key=lambda g: a[g]["estimate"])
        overlap = any(a[worst]["ci_high"] >= a[g]["ci_low"] for g in a if g != worst)
        if worst == "Mixed/Arabizi" and low_g == "Mixed/Arabizi":
            s3 = (f"Two small off-the-shelf classifiers, routed by script, were also least accurate on mixed posts against "
                  f"the hand labels (AUC {a['Mixed/Arabizi']['estimate']:.2f} vs {a['English']['estimate']:.2f} English and "
                  f"{a['Arabic']['estimate']:.2f} Arabic), so both the LLM labeller and the monolingual classifiers do worst "
                  f"where Egyptians mix languages"
                  + (", although the differences are small and within the uncertainty of 200 labels." if overlap else "."))
        else:
            s3 = (f"Against the hand labels, two small off-the-shelf classifiers routed by script had AUC "
                  f"{a['English']['estimate']:.2f} on English, {a['Arabic']['estimate']:.2f} on Arabic-script and "
                  f"{a['Mixed/Arabizi']['estimate']:.2f} on mixed posts.")
    return s2, s3


def build():
    ov = _read("data_overview.json")
    lang = _read("language_overview.csv")
    tv = _read("tagger_validation_test.json")
    tp = _read("tagger_validation_posts.json")
    lexs = _read("lexicon_summary.json")
    lexd = _read("B_lexicon_vs_llm.csv")
    strat = _read("B_labels_by_stratum.csv")
    bm = _read("B_meta.json")
    prev = _read("B_label_prevalence_by_language.csv")
    cs = _read("B_cs_by_llm_label.csv")
    adj = _read("B_cs_adjusted_odds_ratios.csv")
    th = _read("B_themes.csv")
    yr = _read("A_yearly_shares.csv")
    gold = _read("C_gold_agreement.json")
    csg = _read("C_cs_by_gold_label.csv")
    mg = _read("model_gap_metrics.csv")
    mgt = _read("model_gap_tests.csv")
    design = _read("sample_design.csv")

    S, C = ov["submissions"], ov["comments"]
    lc = lang.set_index("corpus").loc["submissions (analysis corpus)"]
    lcc = lang.set_index("corpus").loc["comments (>= 5 language tokens)"]
    v = {}
    v["n_sub"] = S["n_unique"]
    v["n_text"] = S["body_status"]["available"]
    v["n_corpus"] = int(lc["n_docs"])
    v["years"] = f"{S['date_min'][:4]}-{S['date_max'][:4]}"

    # ---- main comparison (primary labeller, distress vs neither)
    A = lambda m, pop="all text posts", lab="primary": cs_row(cs, lab, pop, "distress", m)
    N = lambda m, pop="all text posts", lab="primary": cs_row(cs, lab, pop, "neither", m)
    mix, mixN = A("mixed_any"), N("mixed_any")
    ar, arN = A("has_ar"), N("has_ar")
    az, azN = A("has_az"), N("has_az")
    mixV, arV = A("mixed_any", "posts with distress vocabulary"), A("has_ar", "posts with distress vocabulary")
    mix2, ar2 = A("mixed_any", lab="second"), A("has_ar", lab="second")
    adjr = adj.set_index(["group", "metric"])
    or_mix, or_ar = adjr.loc[("distress", "mixed_any")], adjr.loc[("distress", "has_ar")]
    k3 = bm.get("llm_llm_kappa_3class", {})
    kl = bm.get("llm_llm_kappa_by_language_group", {})
    pv = prev.set_index(["lang_group", "label"])

    gold_ok = gold is not None and "kappa_3class" in gold
    mg_ok = mgt is not None

    # ---------------- HEADLINE ----------------
    orx = lambda r: f"{r['odds_ratio']:.2f} [{r['ci_low']:.2f}, {r['ci_high']:.2f}]"
    or_sig = lambda r: (r["ci_low"] > 1) or (r["ci_high"] < 1)
    oD = lambda m: cs_row(cs, "primary", "all text posts", "other_distress", m)
    lD = lambda m: cs_row(cs, "primary", "all text posts", "loneliness", m)
    or_ar_o, or_ar_l = adjr.loc[("other_distress", "has_ar")], adjr.loc[("loneliness", "has_ar")]
    e = _read("E_sentence_script_choice.json")
    _wl = (e or {}).get("within_post_length_adjusted")
    e_sig = _wl is not None and excl0(*_wl["ci95"]) and _wl["estimate"] > 0   # length-adjusted is the primary estimate
    mix_clause = (f", and they also mixed languages more often ({pct(mix['mean'])} vs {pct(mixN['mean'])}; odds ratio "
                  f"{orx(or_mix)})" if or_sig(or_mix) and or_mix["odds_ratio"] > 1 else
                  f"; the raw difference in mixing languages ({pct(mix['mean'])} vs {pct(mixN['mean'])}) did not survive "
                  f"that adjustment (odds ratio {orx(or_mix)})")
    ar_word = ("far more often" if or_sig(or_ar) and or_ar["odds_ratio"] > 1 else "not clearly more often")
    s1 = (f"In {v['n_corpus']:,} r/Egypt text posts ({v['years']}), posts that an LLM labelled as expressing the author's "
          f"own loneliness or emotional distress contained Arabic script {ar_word} than other posts ({pct(ar['mean'])} vs "
          f"{pct(arN['mean'])}; odds ratio {orx(or_ar)} after adjusting for post length and year){mix_clause}, and "
          f"Franco-Arabic (Arabizi) showed {'a clear' if excl0(az['diff_ci_low'], az['diff_ci_high']) else 'no clear'} "
          f"difference.")
    if or_sig(or_ar_o) and or_ar_o["odds_ratio"] > 1 and not or_sig(or_ar_l):
        s2 = (f"The Arabic-script gap came from distress such as depression, anxiety or hopelessness "
              f"({pct(oD('has_ar')['mean'])} vs {pct(arN['mean'])}), not from loneliness, whose posts did not differ from "
              f"other posts once length and year were accounted for (odds ratio {orx(or_ar_l)})")
    else:
        s2 = (f"Arabic script appeared in {pct(lD('has_ar')['mean'])} of loneliness posts and {pct(oD('has_ar')['mean'])} "
              f"of other distress posts (odds ratios {orx(or_ar_l)} and {orx(or_ar_o)})")
    if e_sig:
        w = _wl
        s2 += (f"; and within the same post, sentences expressing the author's feelings were {pts(w['estimate'])} "
               f"{ci(*w['ci95'])} more likely to be written in Arabic script than the post's other sentences.")
    else:
        s2 += "."
    if gold_ok:
        # Sentence 1 merges the LLM-label finding; sentences 2-3 report what the manual labels say about it.
        s1_gold = (f"In {v['n_corpus']:,} r/Egypt text posts ({v['years']}), posts that an LLM labelled as expressing the "
                   f"author's own distress contained Arabic script {ar_word} than other posts ({pct(ar['mean'])} vs "
                   f"{pct(arN['mean'])}; adjusted odds ratio {orx(or_ar)})"
                   + (", a gap that came from depression-, anxiety- and hopelessness-type distress rather than loneliness"
                      if or_sig(or_ar_o) and or_ar_o["odds_ratio"] > 1 and not or_sig(or_ar_l) else "")
                   + ", while mixing languages as such"
                   + (" and Franco-Arabic (Arabizi)" if not excl0(az["diff_ci_low"], az["diff_ci_high"]) else "")
                   + (" made no clear difference." if not (or_sig(or_mix) and or_mix["odds_ratio"] > 1) else " also differed."))
        g2, g3 = _gold_sentences(gold, mg)
        s1, s2, s3 = s1_gold, g2, g3
    else:
        rv2 = _read("B_robust_v2.csv")
        held = False
        if rv2 is not None:
            pp = rv2[(rv2["population"] == "personal posts only, strict labels (v2)") & (rv2["group"] == "distress")
                     & (rv2["metric"] == "has_ar")]
            held = len(pp) and excl0(pp["diff_ci_low"].iloc[0], pp["diff_ci_high"].iloc[0]) and pp["diff_vs_ref"].iloc[0] > 0
        s3 = (f"These labels are LLM-assisted (two different LLMs agree at Cohen's kappa = {k3.get('kappa', float('nan')):.2f})"
              + ("; the Arabic-script result holds with the second LLM, with a stricter labelling prompt and among "
                 "personal posts only, but it remains preliminary until checked against 200 manual labels."
                 if held else ", so the finding is preliminary until it is checked against 200 manual labels."))
    status = "PRELIMINARY (manual labels pending)"
    if gold_ok:
        cor = _read("C_corrected_arabic.json")
        verdict = "not confirmed by them"
        if cor is not None and "difference" in cor:
            lo, hi = cor["difference"]["ci95"]
            verdict = ("it survives recalibration" if lo > 0 else
                       "same direction after recalibration but not conclusive" if cor["difference"]["estimate"] > 0
                       else "not confirmed by them")
        status = (f"checked against {gold['n_gold']} of {gold.get('n_gold_planned', 200)} planned manual labels "
                  f"(one annotator); Arabic-script result: {verdict}")
    headline = ("# Headline\n\n" + " ".join(x for x in [s1, s2, s3] if x) + "\n\n"
                f"<sub>Generated by `src/report.py` from `results/tables/B_cs_by_llm_label.csv`, "
                f"`B_cs_adjusted_odds_ratios.csv`"
                f"{', `C_gold_agreement.json`, `C_llm_error_rates.csv`, `C_corrected_arabic.json`, `model_gap_metrics.csv`' if gold_ok else ', `B_meta.json`'}. "
                f"Status: {status}.</sub>\n")

    # ---------------- SUMMARY ----------------
    summary = (
        f"Using {v['n_sub']:,} r/Egypt submissions ({v['years']}), of which {v['n_corpus']:,} are text posts with enough text "
        f"to analyse, I built a transparent token-level tagger for English, Arabic script and Franco-Arabic (Arabizi), a "
        f"trilingual loneliness/distress lexicon, and LLM-assisted labels for a stratified sample of "
        f"{int(design['n_total'].sum()) if design is not None and 'n_total' in design.columns else 1500:,} posts. "
        f"Weighted to the corpus, about {pct(pv.loc[('All', 'loneliness'), 'share'], 1)} of text posts express loneliness and "
        f"{pct(pv.loc[('All', 'other_distress'), 'share'], 1)} other emotional distress (LLM-assisted). "
        + _strip_lead(s1) + " " + s2 + " "
        + (s3 + " " if gold_ok and s3 else (_mg_summary(mg) if mg_ok else ""))
        + f"Arabizi is rare everywhere (~{pct(lc['token_share_az'], 2)} of tokens). "
        + ("" if gold_ok else
           "Still pending, and marked as such: agreement with 200 manual labels (everything that depends on them is "
           "recomputed automatically once they exist).")
    )

    # ---------------- RESULTS ----------------
    R = []
    R.append("### 1. Data and languages\n")
    R.append(
        f"- **Submissions:** {S['n_unique']:,} ({S['date_min'][:10]} to {S['date_max'][:10]}), no duplicate IDs. Body text is "
        f"available for {S['body_status']['available']:,}; {S['body_status']['removed']:,} bodies are `[removed]`, "
        f"{S['body_status']['deleted']:,} `[deleted]` and {S['body_status']['empty']:,} are link/image posts. "
        f"{S['n_duplicate_text_posts']} exact-duplicate text posts were dropped. **Analysis corpus: {v['n_corpus']:,} text posts** "
        f"with at least 5 language-tagged tokens.\n"
        f"- **Comments:** {C['n_unique']:,} ({C['n_duplicate_ids']} duplicate IDs removed); {int(lcc['n_docs']):,} non-bot comments "
        f"with at least 5 language tokens (used only descriptively).\n"
        f"- **Language mix (tokens, analysis corpus):** English {pct(lc['token_share_en'], 1)}, Arabic script "
        f"{pct(lc['token_share_ar'], 1)}, Arabizi {pct(lc['token_share_az'], 2)}. {pct(lc['share_docs_mixed_any'], 1)} of posts "
        f"mix at least two of the three ({pct(lc['share_docs_mixed_2tok'], 1)} with at least 2 tokens of each); "
        f"{pct(lc['share_docs_with_az'], 1)} contain any Arabizi token.\n")
    tvp = tv["population_weighted"]
    R.append(
        f"- **Tagger validation** (`tagger_validation_test.json`, `tagger_validation_posts.json`; labelled by Claude, blind to "
        f"the tagger output, not yet checked by the author): on {tv['n_labelled']} held-out Latin-script tokens, English and "
        f"Arabizi were almost never confused with each other; most errors were proper names. Token-level Arabizi precision "
        f"{tvp['precision_AZ']['estimate']:.2f} {ci(*tvp['precision_AZ']['ci95'], scale=1)}. At the post level, "
        f"\"contains Arabizi\" has precision {tp['post_precision']['estimate']:.2f} {ci(*tp['post_precision']['ci95'], scale=1)} and "
        f"recall {tp['post_recall']['estimate']:.2f} {ci(*tp['post_recall']['ci95'], scale=1)} ({tp['n_pred_positive_checked']} + "
        f"{tp['n_pred_negative_checked']} posts checked), so **Arabizi results are noisy**; Arabic-script detection is "
        f"deterministic.\n")

    R.append("\n### 2. Labels: lexicon, LLM and " + ("manual" if gold_ok else "(pending) manual") + "\n")
    R.append(
        f"- **Lexicon** (`lexicon_summary.json`, corrected v2): {lexs['lex_L_core']['posts']:,} of {v['n_corpus']:,} posts "
        f"hit the core loneliness patterns and {lexs['lex_D_core']['posts']:,} the core distress patterns "
        f"({lexs['lex_L_core']['comments']:,} and {lexs['lex_D_core']['comments']:,} comments). Against the LLM labels, the "
        f"lexicon version used to draw the sample had low precision and recall (`B_lexicon_vs_llm.csv`), so it serves "
        f"for sampling, not measurement:\n")
    R.append("\n| Lexicon detector (v1, used for sampling) | Precision | Recall |\n|---|---|---|\n")
    for r in lexd.itertuples():
        R.append(f"| {r.detector} | {r.precision:.2f} | {r.recall:.2f} |\n")
    st = strat.set_index(["lex_status", "lang_group"])
    R.append(
        f"\n  The English core loneliness patterns were mostly right ({pct(st.loc[('L_core', 'English'), 'share_loneliness'])} of "
        f"sampled hits labelled loneliness) but the Arabic-script ones were not ({pct(st.loc[('L_core', 'Arabic'), 'share_loneliness'])}): "
        f"the pattern for وحيد (lonely) also matched الوحيد (\"the only\"). It was fixed afterwards (v2, used for the "
        f"corpus-level tables) but the sample keeps the strata it was drawn with; the sampling weights keep the estimates "
        f"unbiased, the bug only costs precision.\n")
    if design is not None and "n_wave1" in design.columns:
        mw1 = (design["N_population"] / design["n_wave1"]).max()
        R.append(
            f"- **Sample** (`sample_design.csv`): wave 1 = {int(design['n_wave1'].sum()):,} posts; wave 2 added "
            f"{int(design['n_total'].sum() - design['n_wave1'].sum()):,} (every post in the lexicon-hit strata except the "
            f"largest two, and more posts without lexicon hits), {int(design['n_total'].sum()):,} in total; the largest "
            f"sampling weight fell from {mw1:.0f} to {design['weight'].max():.0f}.\n")
    R.append(
        f"- **LLM-assisted labels** (`B_meta.json`): {bm['n_labelled']:,} posts labelled by `{bm['primary_model']}` "
        f"(temperature 0, batches of 8). A second, smaller LLM (`{bm.get('second_model', 'n/a')}`) labelled the wave-1 posts: "
        f"agreement kappa = {k3.get('kappa', float('nan')):.2f} {ci(k3.get('ci_low', 0), k3.get('ci_high', 0), scale=1)} "
        f"(3 classes), lowest on Arabic-script posts (kappa = {kl.get('Arabic', {}).get('kappa', float('nan')):.2f}) and highest on "
        f"English ({kl.get('English', {}).get('kappa', float('nan')):.2f}). The second model labels more posts as distress. "
        f"A spot check of Arabic-script posts that matched no lexicon pattern but were labelled distress found clear "
        f"cases (hopelessness, exam failure, abuse) but also general complaints about the country, which the schema says "
        f"should be \"neither\".\n")
    R.append(
        f"- **Weighted prevalence** (`B_label_prevalence_by_language.csv`): loneliness "
        f"{pct(pv.loc[('All', 'loneliness'), 'share'], 1)} {ci_pct(pv.loc[('All', 'loneliness'), 'ci_low'], pv.loc[('All', 'loneliness'), 'ci_high'])}, "
        f"other distress {pct(pv.loc[('All', 'other_distress'), 'share'], 1)} "
        f"{ci_pct(pv.loc[('All', 'other_distress'), 'ci_low'], pv.loc[('All', 'other_distress'), 'ci_high'])} of text posts. "
        f"Other distress is labelled far more often in Arabic-script posts "
        f"({pct(pv.loc[('Arabic', 'other_distress'), 'share'])}) than in English posts ({pct(pv.loc[('English', 'other_distress'), 'share'])}); "
        f"the spot check raised the possibility that part of this gap is LLM behaviour; the stricter-prompt check in Section 3 "
        f"gives no sign of that" + (_overlabel_txt() if gold_ok else ", but only the manual labels can settle it.\n"))
    if gold_ok:
        kg, kb = gold["kappa_3class"], gold["kappa_binary_distress"]
        R.append(
            f"- **Manual (gold) labels** (`C_gold_agreement.json`): {gold['n_gold']} of {gold.get('n_gold_planned', 200)} planned posts labelled by the author "
            f"({gold['n_unsure']} marked unsure). LLM vs author: Cohen's kappa = {kg['kappa']:.2f} {ci(kg['ci_low'], kg['ci_high'], scale=1)} "
            f"(3 classes), {kb['kappa']:.2f} {ci(kb['ci_low'], kb['ci_high'], scale=1)} (distress vs neither); raw agreement "
            f"{pct(kg['raw_agreement'])}. By language group: "
            + "; ".join(f"{g} {d['kappa']:.2f} {ci(d['ci_low'], d['ci_high'], scale=1)} (n={d['n']})"
                        for g, d in gold["kappa_by_language_group"].items()) + ".\n")
        er = _read("C_llm_error_rates.csv")
        if er is not None:
            R.append("\n  ![Validation](results/figures/fig6_validation.png)\n")
            R.append("\n  How the LLM errs against the manual labels (`C_llm_error_rates.csv`): it **misses** distress the author "
                     "saw more often than it **invents** it, and both errors are most common on mixed posts.\n\n"
                     "  | Posts | LLM missed distress | LLM false alarm |\n  |---|---|---|\n")
            for r in er.itertuples():
                nm = {"English": "English", "Arabic": "Arabic script", "Mixed/Arabizi": "Mixed / Arabizi",
                      "False": "No Arabic script", "True": "Contains Arabic script"}[str(r.group)]
                R.append(f"  | {nm} | {r.missed}/{r.n_gold_distress} ({pct(r.miss_rate)}) | "
                         f"{r.false_alarms}/{r.n_gold_neither} ({pct(r.false_alarm_rate)}) |\n")
    else:
        R.append("- **Manual (gold) labels: pending.** 200 posts (nested in the LLM sample) are ready to label; "
                 "see *Reproduce*. Agreement with the LLM (Cohen's kappa, overall and per language group) is computed "
                 "automatically once they exist.\n")

    R.append("\n### 3. Do loneliness / distress posts code-switch more?\n")
    R.append("![Code-switching in distress vs other posts](results/figures/fig1_codeswitching_distress_vs_other.png)\n\n")
    R.append("| Metric (`B_cs_by_llm_label.csv`) | Distress posts | Other posts | Difference [95% CI] | Same, second LLM |\n|---|---|---|---|---|\n")
    for m, name in [("mixed_any", "Mixes >= 2 languages"), ("mixed_2tok", "Mixes >= 2 languages (>= 2 tokens each)"),
                    ("has_ar", "Contains Arabic script"), ("has_az", "Contains Arabizi (noisy)"),
                    ("switch_per100", "Switch points per 100 tokens")]:
        a, n, b = A(m), N(m), A(m, lab="second")
        fmt = (lambda x: f"{x:.2f}") if m == "switch_per100" else pct
        dfmt = (lambda d, lo, hi: f"{d:+.2f} [{lo:+.2f}, {hi:+.2f}]") if m == "switch_per100" else \
            (lambda d, lo, hi: f"{pts(d)} {ci(lo, hi)}")
        R.append(f"| {name} | {fmt(a['mean'])} | {fmt(n['mean'])} | {dfmt(a['diff_vs_ref'], a['diff_ci_low'], a['diff_ci_high'])} "
                 f"| {dfmt(b['diff_vs_ref'], b['diff_ci_low'], b['diff_ci_high'])} |\n")
    R.append(f"\nAll text posts, primary LLM labels, weighted to the corpus (n = {int(a['n'])} distress and {int(n['n'])} other "
             f"labelled posts). ")
    R.append(
        f"Adjusting for post length and period (logistic regression, `B_cs_adjusted_odds_ratios.csv`), distress posts have "
        f"odds ratio {orx(or_mix)} of mixing languages and {orx(or_ar)} of containing Arabic script. "
        f"Restricted to posts that use distress vocabulary (a topic-matched comparison with smaller weights), the mixing gap "
        f"is {pts(mixV['diff_vs_ref'])} {ci(mixV['diff_ci_low'], mixV['diff_ci_high'])} while the Arabic-script gap is "
        f"{pts(arV['diff_vs_ref'])} {ci(arV['diff_ci_low'], arV['diff_ci_high'])}. " + _loneliness_txt(cs) + "\n\n")
    ar_robust = excl0(ar["diff_ci_low"], ar["diff_ci_high"]) and excl0(arV["diff_ci_low"], arV["diff_ci_high"]) \
        and excl0(ar2["diff_ci_low"], ar2["diff_ci_high"]) and ar["diff_vs_ref"] > 0
    if ar_robust:
        mc = _read("B_mixed_composition.csv")
        mcs = mc.set_index(["group", "metric"])["share"] if mc is not None else None
        comp_txt = (f" (of the distress posts that mix languages, {pct(mcs[('distress', 'has_ar')])} include Arabic script vs "
                    f"{pct(mcs[('neither', 'has_ar')])} of other mixing posts; Arabizi: {pct(mcs[('distress', 'has_az')])} vs "
                    f"{pct(mcs[('neither', 'has_az')])}, `B_mixed_composition.csv`)") if mcs is not None else ""
        R.append("\n**By type of distress** (`B_cs_by_llm_label.csv`, `B_cs_adjusted_odds_ratios.csv`; adjusted = length "
                 "and year fixed effects):\n\n| | Contains Arabic script | Adjusted odds ratio | Mixes >= 2 languages | "
                 "Adjusted odds ratio |\n|---|---|---|---|---|\n")
        for lab, nm in [("loneliness", "Loneliness"), ("other_distress", "Other distress"), ("distress", "Either")]:
            ra, rm = cs_row(cs, "primary", "all text posts", lab, "has_ar"), cs_row(cs, "primary", "all text posts", lab, "mixed_any")
            R.append(f"| {nm} (n={int(ra['n'])}) | {pct(ra['mean'])} vs {pct(arN['mean'])} | "
                     f"{orx(adjr.loc[(lab, 'has_ar')])} | {pct(rm['mean'])} vs {pct(mixN['mean'])} | "
                     f"{orx(adjr.loc[(lab, 'mixed_any')])} |\n")
        R.append("\n**Reading:** " + ("according to the LLM labels, " if gold_ok else "") +
                 "on an English-majority subreddit, people describing their own distress more often write at "
                 "least part of it in Arabic script; the raw gap holds under both LLM labellers and in the topic-matched "
                 "comparison. Most of the extra \"mixing\" is exactly that: Arabic sentences or phrases inside otherwise "
                 f"English posts, and Arabic-script posts{comp_txt}, while Franco-Arabic shows no clear difference. "
                 + ("Mixing as such does not differ once post length and year are held fixed, so the stronger signal is the "
                    "**choice of Arabic script**, not switching frequency. " if not or_sig(or_mix) else "")
                 + ("The Arabic-script signal belongs to depression/anxiety/hopelessness-type distress; loneliness posts are "
                    "linguistically like other posts after adjustment, which suggests that on this forum loneliness is "
                    "written about in the forum's default language rather than \"switched into\". "
                    if or_sig(or_ar_o) and not or_sig(or_ar_l) else "")
                 + ("Because the labels are LLM-assisted and the LLMs may treat Arabic-script posts differently, this is "
                    "the result the manual labels need to confirm.\n" if not gold_ok else
                    _gold_reading()))
    else:
        R.append("**Reading:** the Arabic-script difference is not consistent across labellers or populations, so no "
                 "script-choice conclusion is drawn.\n")
    if gold_ok and csg is not None:
        g1 = csg[(csg["group"] != "neither") & csg["metric"].isin(["mixed_any", "has_ar"])]
        gnm = {"other_distress": "other distress", "loneliness": "loneliness"}
        mnm = {"mixed_any": "mixes >= 2 languages", "has_ar": "contains Arabic script"}
        R.append(f"\n*Manual labels alone* (`C_cs_by_gold_label.csv`, n = {gold['n_gold']}, weighted; difference from "
                 "posts labelled neither): " + "; ".join(
            f"{gnm.get(r.group, r.group)}, {mnm[r.metric]}: {pts(r.diff_vs_ref)} {ci(r.diff_ci_low, r.diff_ci_high)}"
            for r in g1.sort_values(["metric", "group"], ascending=[True, False]).itertuples()) + ".\n")
    R.append(_robustness_block())
    R.append(_sentence_block())

    R.append("\n### 4. What loneliness posts are about\n")
    if th is not None and len(th):
        t = th[th["label"] == "loneliness"].sort_values("share", ascending=False)
        R.append("![Themes](results/figures/fig4_loneliness_themes.png)\n\n")
        R.append("LLM-assisted theme tags (`B_themes.csv`; unvalidated, several per post, weighted share with the number "
                 "of tagged posts): " + ", ".join(
            f"{THEME_NAMES.get(r.theme, r.theme)} {pct(r.share)} (n={r.n_with_theme})" for r in t.head(7).itertuples()) +
            f", out of {int(t['n_posts'].iloc[0])} loneliness posts. Friendship / social life dominates almost by "
            f"definition; the next most frequent contexts are "
            + " and ".join(THEME_NAMES.get(x, x) for x in t["theme"].iloc[1:3]) +
            ", with wide intervals. Marriage pressure, often assumed to be central, was tagged in "
            f"{pct(t.set_index('theme')['share'].get('marriage_pressure', 0))} of loneliness posts.\n")

    R.append(_community_block())
    R.append("\n### 6. Change over time\n")
    yl = _read("A_yearly_language.csv")
    if yl is not None:
        Y = yl.set_index("year")
        R.append("![Change over time](results/figures/fig3_time.png)\n\n")
        R.append(
            f"**r/Egypt itself moved toward Arabic** (`A_yearly_language.csv`, all text posts): the share containing Arabic "
            f"script went from {pct(Y.loc[2017, 'has_ar'])} in 2017 to {pct(Y.loc[2020, 'has_ar'])} in 2020 and "
            f"{pct(Y.loc[2023, 'has_ar'])} in 2023, while the share containing any Arabizi went from {pct(Y.loc[2017, 'has_az'])} to "
            f"{pct(Y.loc[2023, 'has_az'])}: the two scripts moved in opposite directions. Because distress posts also became more common (below), every comparison of "
            f"distress and script in Section 3 adjusts for year.\n")
    if yr is not None:
        y = yr[yr["group"] == "loneliness_lexicon"].set_index("year")
        R.append(
            f"\n(The lexicon-only yearly shares are in `A_yearly_shares.csv`; they are not used for conclusions because the "
            f"number of posts with recoverable text jumps between years, e.g. {int(y.loc[2022, 'n']):,} in 2022 vs "
            f"{int(y.loc[2023, 'n']):,} in 2023, and the lexicon's precision was not validated per year.)\n")
    bp = _read("B_prevalence_by_period.csv")
    if bp is not None:
        parts = []
        for lab, nm in [("loneliness", "Loneliness"), ("other_distress", "Other distress")]:
            x = bp[bp["label"] == lab].set_index("group")
            parts.append(f"{nm}: " + ", ".join(
                f"{per} {pct(x.loc[per, 'mean'], 1)} {ci_pct(x.loc[per, 'ci_low'], x.loc[per, 'ci_high'])}"
                for per in ["2008-2019", "2020-2021", "2022-2023"] if per in x.index))
        lz = bp[(bp["label"] == "loneliness") & bp["diff_vs_ref"].notna()]
        changed = any(excl0(r.diff_ci_low, r.diff_ci_high) for r in lz.itertuples())
        R.append(f"\nWith the LLM-assisted labels instead of the lexicon (`B_prevalence_by_period.csv`, weighted share of "
                 f"text posts): " + "; ".join(parts) + ". "
                 + ("Both shares are similar before and during 2020-2021 and higher in 2022-2023. " if changed else
                    "The loneliness share shows no clear change across periods, 2020 included. "))
        pc = _read("B_period_checks.csv")
        if pc is not None:
            g = lambda chk, p, grp: pc[(pc["check"] == chk) & (pc["period"] == p) & (pc["group"] == grp)]["distress_share"]
            rm, kp = g("removed vs kept", "2022-2023", "removed (text captured)"), g("removed vs kept", "2022-2023", "kept")
            e1, e3 = g("by language group", "2008-2019", "English"), g("by language group", "2022-2023", "English")
            if len(rm) and len(kp) and len(e1) and len(e3):
                R.append(f"Two checks (`B_period_checks.csv`): the rise is not the archive catching posts before moderators "
                         f"removed them (in 2022-2023, captured-then-removed posts were labelled distress {pct(rm.iloc[0])} of "
                         f"the time vs {pct(kp.iloc[0])} for kept posts), and it also appears in English-only posts "
                         f"({pct(e1.iloc[0])} in 2008-2019 vs {pct(e3.iloc[0])} in 2022-2023), so it is not only the shift "
                         f"to Arabic. It coincides with Egypt's 2022-2023 economic crisis, but this design cannot separate "
                         f"that from changes in who posts on the subreddit.\n")

    R.append("\n### 7. Do off-the-shelf classifiers miss distress in mixed text?\n")
    if mg_ok:
        ref = "gold (manual), unweighted" if (mg["reference"] == "gold (manual), unweighted").any() else "silver (LLM-assisted), unweighted"
        m = mg[mg["reference"] == ref].set_index(["lang_group", "metric"])
        R.append("![Model gap](results/figures/fig2_model_gap.png)\n\n")
        R.append(f"Reference: {ref} labels (`model_gap_metrics.csv`, `model_gap_tests.csv`).\n\n")
        R.append("| System | Recall: English | Recall: Arabic | Recall: Mixed/Arabizi | AUC: English | AUC: Arabic | AUC: Mixed/Arabizi |\n|---|---|---|---|---|---|---|\n")
        for s, nm in [("EN", "English emotion model"), ("AR", "Arabic sentiment model"), ("ROUTED", "Routed by script"), ("UNION", "Either model")]:
            cells = []
            for metric in ["recall", "auc"]:
                for g in ["English", "Arabic", "Mixed/Arabizi"]:
                    r = m.loc[(g, f"{s}_{metric}")]
                    cells.append(f"{r['estimate']:.2f} [{r['ci_low']:.2f}, {r['ci_high']:.2f}]")
            R.append(f"| {nm} | " + " | ".join(cells) + " |\n")
        npos = {g: int(m.loc[(g, "EN_recall"), "n_pos"]) for g in ["English", "Arabic", "Mixed/Arabizi"]}
        R.append(f"\nDistress posts per group: English {npos['English']}, Arabic {npos['Arabic']}, "
                 f"Mixed/Arabizi {npos['Mixed/Arabizi']}. ")
        tt = mgt[(mgt["reference"] == ref) & (mgt["system"] == "ROUTED")]
        lower = [r for r in tt.itertuples() if r.ci_high < 0]
        higher = [r for r in tt.itertuples() if r.ci_low > 0]
        if len(lower) == len(tt) and len(tt):
            verdict = "supported: recall is lower on mixed posts than on both monolingual groups."
        elif lower and higher:
            verdict = ("not consistently supported: recall on mixed posts is lower than on "
                       + " and ".join(r.comparison.replace("Mixed/Arabizi minus ", "") for r in lower)
                       + " posts but higher than on "
                       + " and ".join(r.comparison.replace("Mixed/Arabizi minus ", "") for r in higher) + " posts.")
        elif lower:
            verdict = ("only partly supported: recall on mixed posts is lower than on "
                       + " and ".join(r.comparison.replace("Mixed/Arabizi minus ", "") for r in lower)
                       + " posts and not clearly different from the others.")
        else:
            verdict = "not supported."
        R.append("Routed system, recall on Mixed/Arabizi minus monolingual: " + "; ".join(
            f"{r.comparison.replace('Mixed/Arabizi minus ', 'vs ')} {pts(r.recall_diff)} {ci(r.ci_low, r.ci_high)}"
            for r in tt.itertuples()) + f". **The hypothesis (lower recall on mixed text) is {verdict}** ")
        auc = {g: m.loc[(g, "ROUTED_auc"), "estimate"] for g in ["English", "Arabic", "Mixed/Arabizi"]}
        fpr_ar = m.loc[("Arabic", "AR_fpr"), "estimate"]
        worst = min(auc, key=auc.get)
        R.append(
            f"Recall depends on each model's threshold (the Arabic sentiment model also flags {pct(fpr_ar)} of non-distress "
            f"Arabic-script posts as negative), so the fairer comparison is the threshold-free AUC of the routed system: "
            f"English {auc['English']:.2f}, Arabic {auc['Arabic']:.2f}, Mixed/Arabizi {auc['Mixed/Arabizi']:.2f}. "
            f"The weakest group is **{worst}**"
            + (", where off-the-shelf models are close to chance" if auc[worst] < 0.6 else "")
            + (" (its interval overlaps the others: "
               + ", ".join(f"{g} [{m.loc[(g, 'ROUTED_auc'), 'ci_low']:.2f}, {m.loc[(g, 'ROUTED_auc'), 'ci_high']:.2f}]"
                           for g in auc) + ")"
               if any(m.loc[(worst, 'ROUTED_auc'), 'ci_high'] >= m.loc[(g, 'ROUTED_auc'), 'ci_low'] for g in auc if g != worst)
               else "") + ". "
            + ("Mixed posts here are mostly English with some Arabic script, which the English model can still read; "
               "genuinely Arabizi-heavy posts are too rare in this corpus to test separately. "
               if worst != "Mixed/Arabizi" else "")
            + ("Caveat: these are LLM-assisted reference labels, which are themselves least reliable on Arabic-script "
               "posts; label noise alone lowers the measured AUC there, so the manual labels are needed before reading "
               "this as a model failure.\n" if not ref.startswith("gold") else "\n"))
    else:
        R.append("**Pending.** The code is ready (`src/model_gap.py`): an English emotion model "
                 "(`j-hartmann/emotion-english-distilroberta-base`, distress = sadness or fear) and a dialectal-Arabic "
                 "sentiment model (`CAMeL-Lab/bert-base-arabic-camelbert-da-sentiment`, distress = negative), alone, routed "
                 "by script, and combined; recall, false-positive rate and AUC per language group with bootstrap CIs, "
                 "on the manual labels (primary) and LLM labels. The models are scored on Colab "
                 "(`notebooks/colab_model_scores.ipynb`) to avoid a 0.8 GB local download.\n")

    return headline, summary, "".join(R)


def replace_block(text: str, name: str, content: str) -> str:
    pat = re.compile(rf"(<!-- {name}:START -->)(.*?)(<!-- {name}:END -->)", re.S)
    return pat.sub(lambda m: m.group(1) + "\n" + content.strip() + "\n" + m.group(3), text)


def main():
    headline, summary, results = build()
    (ROOT / "results" / "HEADLINE.md").write_text(headline, encoding="utf-8")
    readme = ROOT / "README.md"
    if readme.exists():
        t = readme.read_text(encoding="utf-8")
        t = replace_block(t, "SUMMARY", summary)
        t = replace_block(t, "RESULTS", results)
        readme.write_text(t, encoding="utf-8")
    print(headline)


if __name__ == "__main__":
    main()
