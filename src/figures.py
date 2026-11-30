"""Stage 8: figures, drawn only from the tables in results/tables/ (so every plotted number is on file)."""
from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .paths import FIGURES, TABLES

# Reference palette (dataviz skill): first three categorical slots + neutral gray for the reference group.
C1, C2, C3 = "#257de0", "#f47230", "#00b894"
NEUTRAL = "#8a8a8a"
TEXT, TEXT2, GRID = "#191919", "#666666", "#e6e6e6"
LABEL_COLORS = {"loneliness": C1, "other_distress": C2, "neither": NEUTRAL,
                "loneliness_lexicon": C1, "distress_lexicon": C2, "other": NEUTRAL}
LABEL_NAMES = {"loneliness": "Loneliness", "other_distress": "Other distress", "neither": "Neither",
               "loneliness_lexicon": "Loneliness lexicon hit", "distress_lexicon": "Distress lexicon hit (no loneliness hit)",
               "other": "No core lexicon hit"}
METRIC_NAMES = {"mixed_any": "Mixes 2+ languages\n(>= 1 token each)", "mixed_2tok": "Mixes 2+ languages\n(>= 2 tokens each)",
                "has_ar": "Contains Arabic script", "has_az": "Contains Arabizi\n(noisy measure)"}


def _style(ax):
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.spines["bottom"].set_color(GRID)
    ax.tick_params(colors=TEXT2, labelsize=9, length=0)
    ax.grid(axis="x", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def fig_cs(table: str, groups: list[str], title: str, subtitle: str, out: str):
    df = pd.read_csv(TABLES / table)
    metrics = [m for m in METRIC_NAMES if m in set(df["metric"])]
    fig, ax = plt.subplots(figsize=(7.6, 0.95 * len(metrics) + 1.6), dpi=200)
    off = np.linspace(-0.22, 0.22, len(groups))
    for gi, g in enumerate(groups):
        d = df[df["group"] == g].set_index("metric").reindex(metrics)
        y = np.arange(len(metrics)) + off[gi]
        ax.errorbar(d["mean"] * 100, y, xerr=[(d["mean"] - d["ci_low"]) * 100, (d["ci_high"] - d["mean"]) * 100],
                    fmt="o", ms=6, color=LABEL_COLORS[g], ecolor=LABEL_COLORS[g], elinewidth=1.6, capsize=0,
                    mec="white", mew=1.2, label=f"{LABEL_NAMES[g]} (n={int(d['n'].iloc[0]):,})")
    ax.set_yticks(np.arange(len(metrics)), [METRIC_NAMES[m] for m in metrics], color=TEXT, fontsize=9)
    ax.invert_yaxis()
    ax.set_xlabel("% of posts (95% CI)", color=TEXT2, fontsize=9)
    ax.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:.0f}%"))
    _style(ax)
    ax.legend(frameon=False, fontsize=8.5, loc="lower right", labelcolor=TEXT)
    fig.suptitle(title, x=0.02, ha="left", fontsize=11.5, color=TEXT, fontweight="bold")
    ax.set_title(subtitle, loc="left", fontsize=8.5, color=TEXT2)
    fig.tight_layout()
    fig.savefig(FIGURES / out, facecolor="white")
    plt.close(fig)


def fig_cs_two_panel(out: str = "fig1_codeswitching_distress_vs_other.png"):
    """Main figure: distress (loneliness or other distress) vs other posts, primary LLM labeller,
    left = all text posts (weighted to the corpus), right = posts that use distress vocabulary."""
    p = TABLES / "B_cs_by_llm_label.csv"
    if not p.exists():
        return
    df = pd.read_csv(p)
    df = df[(df["labeller"] == "primary") & df["group"].isin(["distress", "neither"])]
    metrics = ["mixed_any", "mixed_2tok", "has_ar", "has_az"]
    pops = ["all text posts", "posts with distress vocabulary"]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.6), dpi=200, sharey=True)
    cols = {"distress": C1, "neither": NEUTRAL}
    names = {"distress": "Loneliness or other distress", "neither": "Neither"}
    handles = []
    for ax, pop in zip(axes, pops):
        d0 = df[df["population"] == pop]
        ns = {}
        for gi, g in enumerate(["distress", "neither"]):
            d = d0[d0["group"] == g].set_index("metric").reindex(metrics)
            ns[g] = int(d["n"].iloc[0])
            y = np.arange(len(metrics)) + (-0.13 if gi == 0 else 0.13)
            h = ax.errorbar(d["mean"] * 100, y, xerr=[(d["mean"] - d["ci_low"]) * 100, (d["ci_high"] - d["mean"]) * 100],
                            fmt="o", ms=6.5, color=cols[g], elinewidth=1.8, capsize=0, mec="white", mew=1.2,
                            label=names[g])
            if ax is axes[0]:
                handles.append(h)
            if g == "distress":
                for yi, (m, row) in zip(np.arange(len(metrics)), d.iterrows()):
                    if pd.notna(row.get("diff_vs_ref")):
                        ax.text(1.02, yi, f"{row['diff_vs_ref'] * 100:+.0f} pts\n[{row['diff_ci_low'] * 100:+.0f}, {row['diff_ci_high'] * 100:+.0f}]",
                                transform=ax.get_yaxis_transform(), fontsize=7.2, color=TEXT2, va="center", ha="left",
                                clip_on=False)
        ax.set_yticks(np.arange(len(metrics)), [METRIC_NAMES[m] for m in metrics], color=TEXT, fontsize=8.5)
        ax.set_xlim(0, 100)
        ax.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:.0f}%"))
        _style(ax)
        ax.set_title(f"{pop.capitalize()}  (n = {ns['distress']:,} distress, {ns['neither']:,} neither)",
                     loc="left", fontsize=9, color=TEXT)
    axes[0].invert_yaxis()
    fig.suptitle("Do posts expressing loneliness or distress mix languages more?", x=0.01, ha="left",
                 fontsize=11.5, color=TEXT, fontweight="bold")
    fig.legend(handles=handles, loc="upper left", bbox_to_anchor=(0.01, 0.93), ncol=2, frameon=False,
               fontsize=8, labelcolor=TEXT)
    validated = (TABLES / "C_corrected_arabic.json").exists()
    fig.text(0.01, 0.005, ("LLM-assisted labels; the manual labels do NOT confirm the Arabic-script gap with confidence "
                           "(README, validation). " if validated else
                           "LLM-assisted labels (not yet validated against manual labels); ")
             + "Weighted to the corpus; 95% stratified-bootstrap CIs. Grey text: difference vs 'Neither' (points).",
             fontsize=7.0, color=TEXT2)
    fig.tight_layout(rect=(0, 0.03, 1, 0.9))
    fig.subplots_adjust(wspace=0.32, right=0.92)
    fig.savefig(FIGURES / out, facecolor="white")
    plt.close(fig)


def fig_model_gap():
    p = TABLES / "model_gap_metrics.csv"
    if not p.exists():
        return
    m = pd.read_csv(p)
    refs = list(dict.fromkeys(m["reference"]))
    ref = next((r for r in refs if r == "gold (manual), unweighted"),
               next((r for r in refs if r == "silver (LLM-assisted), unweighted"), refs[0]))
    m = m[m["reference"] == ref]
    systems = [("EN", "English emotion model", C1), ("AR", "Arabic sentiment model", C2), ("ROUTED", "Routed by script", C3)]
    groups = ["English", "Arabic", "Mixed/Arabizi"]
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.6), dpi=200, sharey=False)
    for ax, metric, lab in [(axes[0], "recall", "Recall on distress posts"), (axes[1], "auc", "ROC-AUC (threshold-free)")]:
        off = np.linspace(-0.2, 0.2, len(systems))
        for si, (s, name, col) in enumerate(systems):
            d = m[m["metric"] == f"{s}_{metric}"].set_index("lang_group").reindex(groups)
            x = np.arange(len(groups)) + off[si]
            ax.errorbar(x, d["estimate"], yerr=[d["estimate"] - d["ci_low"], d["ci_high"] - d["estimate"]],
                        fmt="o", ms=6, color=col, elinewidth=1.6, capsize=0, mec="white", mew=1.2, label=name)
        n_pos = m[m["metric"] == "EN_recall"].set_index("lang_group").reindex(groups)["n_pos"]
        ax.set_xticks(range(len(groups)), [f"{g}\n(distress n={int(k)})" for g, k in zip(groups, n_pos)], fontsize=8.5, color=TEXT)
        ax.set_ylim(0, 1.02)
        if metric == "auc":
            ax.axhline(0.5, color=TEXT2, lw=0.8, ls=(0, (3, 3)))
            ax.text(2.45, 0.51, "chance", fontsize=7.5, color=TEXT2, ha="right", va="bottom")
        ax.spines[["top", "right"]].set_visible(False)
        ax.spines[["left", "bottom"]].set_color(GRID)
        ax.tick_params(colors=TEXT2, labelsize=8.5, length=0)
        ax.grid(axis="y", color=GRID, lw=0.8)
        ax.set_axisbelow(True)
        ax.set_title(lab, loc="left", fontsize=9.5, color=TEXT)
    axes[1].legend(frameon=False, fontsize=8, loc="lower right", labelcolor=TEXT)
    fig.suptitle("Off-the-shelf classifiers by language of the post", x=0.01, ha="left", fontsize=11.5,
                 color=TEXT, fontweight="bold")
    fig.text(0.01, 0.005, f"Reference labels: {ref}. Bars: 95% stratified-bootstrap CIs.", fontsize=7.5, color=TEXT2)
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    fig.savefig(FIGURES / "fig2_model_gap.png", facecolor="white")
    plt.close(fig)


def fig_time():
    """Two panels: (A) the language of r/Egypt text posts by year (tagger, whole corpus);
    (B) weighted share of posts labelled loneliness / other distress by period (LLM-assisted)."""
    pl, pp = TABLES / "A_yearly_language.csv", TABLES / "B_prevalence_by_period.csv"
    if not (pl.exists() and pp.exists()):
        return
    yl = pd.read_csv(pl)
    yl = yl[(yl["year"] >= 2013) & (yl["n"] >= 250)]
    bp = pd.read_csv(pp)
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(11, 3.9), dpi=200, gridspec_kw={"width_ratios": [1.5, 1]})
    for m, col, name in [("has_ar", C2, "Contains Arabic script"), ("mixed_any", C1, "Mixes >= 2 languages"),
                         ("has_az", C3, "Contains Arabizi")]:
        a1.fill_between(yl["year"], yl[f"{m}_ci_low"] * 100, yl[f"{m}_ci_high"] * 100, color=col, alpha=0.15, lw=0)
        a1.plot(yl["year"], yl[m] * 100, color=col, lw=2, marker="o", ms=4, mec="white", mew=1, label=name)
    a1.set_xticks(yl["year"], [f"{a}\n{b:,}" for a, b in zip(yl["year"], yl["n"])], fontsize=7)
    a1.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:.0f}%"))
    a1.set_title("A. Language of r/Egypt text posts, by year (all posts; 2nd row = n)", loc="left", fontsize=9, color=TEXT)
    a1.legend(frameon=False, fontsize=7.5, loc="upper left", labelcolor=TEXT)
    periods = ["2008-2019", "2020-2021", "2022-2023"]
    off = {"loneliness": -0.13, "other_distress": 0.13}
    for lab, col, name in [("loneliness", C1, "Loneliness"), ("other_distress", C2, "Other distress")]:
        x = bp[bp["label"] == lab].set_index("group").reindex(periods)
        xs = np.arange(len(periods)) + off[lab]
        a2.errorbar(xs, x["mean"] * 100, yerr=[(x["mean"] - x["ci_low"]) * 100, (x["ci_high"] - x["mean"]) * 100],
                    fmt="o", ms=6, color=col, elinewidth=1.8, capsize=0, mec="white", mew=1.2, label=name)
    a2.set_xticks(range(len(periods)), periods, fontsize=8, color=TEXT)
    a2.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:.0f}%"))
    a2.set_title("B. Posts labelled as distress, by period (weighted)", loc="left", fontsize=9, color=TEXT)
    a2.legend(frameon=False, fontsize=7.5, loc="upper left", labelcolor=TEXT)
    for ax in (a1, a2):
        ax.spines[["top", "right"]].set_visible(False)
        ax.spines[["left", "bottom"]].set_color(GRID)
        ax.tick_params(colors=TEXT2, labelsize=7.5, length=0)
        ax.grid(axis="y", color=GRID, lw=0.8)
        ax.set_axisbelow(True)
        ax.set_ylim(bottom=0)
    fig.suptitle("r/Egypt moved toward Arabic, and distress posts became more common", x=0.01, ha="left",
                 fontsize=11.5, color=TEXT, fontweight="bold")
    fig.text(0.01, 0.005, "A: tagger output, Wilson 95% CIs. B: LLM-assisted labels, 95% stratified-bootstrap CIs. How the "
             "archive captured text differs by year; read both panels as descriptive.", fontsize=7, color=TEXT2)
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    fig.savefig(FIGURES / "fig3_time.png", facecolor="white")
    plt.close(fig)


def fig_trends():
    p = TABLES / "A_yearly_shares.csv"
    if not p.exists():
        return
    y = pd.read_csv(p)
    y = y[(y["year"] >= 2013) & (y["n"] >= 250)]
    fig, ax = plt.subplots(figsize=(7.6, 3.4), dpi=200)
    for g, col, name in [("loneliness_lexicon", C1, "Loneliness lexicon (core)"), ("distress_lexicon", C2, "Distress lexicon (core)")]:
        d = y[y["group"] == g]
        ax.fill_between(d["year"], d["ci_low"] * 100, d["ci_high"] * 100, color=col, alpha=0.15, lw=0)
        ax.plot(d["year"], d["share"] * 100, color=col, lw=2, marker="o", ms=4.5, mec="white", mew=1, label=name)
    ax.axvline(2020, color=TEXT2, lw=0.8, ls=(0, (3, 3)))
    ax.text(2020.1, ax.get_ylim()[1] * 0.95, "2020", fontsize=7.5, color=TEXT2, va="top")
    ax.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:.1f}%"))
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["left", "bottom"]].set_color(GRID)
    ax.tick_params(colors=TEXT2, labelsize=8.5, length=0)
    ax.grid(axis="y", color=GRID, lw=0.8)
    ax.legend(frameon=False, fontsize=8.5, loc="upper left", labelcolor=TEXT)
    ns = y[y["group"] == "loneliness_lexicon"][["year", "n"]]
    ax.set_xticks(ns["year"], [f"{a}\n{b:,}" for a, b in zip(ns["year"], ns["n"])], fontsize=7.5)
    ax.set_ylabel("% of text posts", color=TEXT2, fontsize=9)
    fig.suptitle("Share of r/Egypt text posts matching the core lexicons, by year", x=0.01, ha="left",
                 fontsize=11.5, color=TEXT, fontweight="bold")
    ax.set_title("Lexicon-defined (not validated per year); second tick row = posts with text that year. Bands: Wilson 95% CI.",
                 loc="left", fontsize=7.5, color=TEXT2)
    fig.tight_layout()
    fig.savefig(FIGURES / "fig3_yearly_lexicon_shares.png", facecolor="white")
    plt.close(fig)


def fig_themes():
    p = TABLES / "B_themes.csv"
    if not p.exists():
        return
    t = pd.read_csv(p)
    t = t[t["label"] == "loneliness"].sort_values("share")
    t = t[t["share"] >= 0.03]
    if t.empty:
        return
    fig, ax = plt.subplots(figsize=(7.2, 0.32 * len(t) + 1.4), dpi=200)
    from .report import THEME_NAMES
    ax.barh(t["theme"].map(lambda x: THEME_NAMES.get(x, x.replace("_", " "))), t["share"] * 100, color=C1, height=0.55)
    ax.errorbar(t["share"] * 100, np.arange(len(t)), xerr=[(t["share"] - t["ci_low"]) * 100, (t["ci_high"] - t["share"]) * 100],
                fmt="none", ecolor=TEXT2, elinewidth=1)
    _style(ax)
    ax.tick_params(axis="y", colors=TEXT)
    ax.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:.0f}%"))
    n = int(t["n_posts"].iloc[0])
    fig.suptitle("Life domains mentioned in loneliness posts", x=0.01, ha="left", fontsize=11.5, color=TEXT, fontweight="bold")
    ax.set_title(f"LLM-assisted theme tags (unvalidated), n={n} loneliness posts, weighted; 95% CI", loc="left", fontsize=8, color=TEXT2)
    fig.tight_layout()
    fig.savefig(FIGURES / "fig4_loneliness_themes.png", facecolor="white")
    plt.close(fig)


def fig_sentences():
    import json
    p = TABLES / "E_sentence_script_choice.json"
    if not p.exists():
        return
    e = json.loads(p.read_text(encoding="utf-8"))
    pooled, w = e["pooled_share_arabic"], e["within_post_diff"]
    rows = [("Sentences expressing the\nauthor's own feelings", pooled["feeling"], pooled["feeling_ci95"], C1),
            ("Other sentences in\nthe same posts", pooled["other"], pooled["other_ci95"], NEUTRAL)]
    fig, ax = plt.subplots(figsize=(8.2, 3.0), dpi=200)
    for i, (lab, v, (lo, hi), col) in enumerate(rows):
        ax.errorbar(v * 100, i, xerr=[[(v - lo) * 100], [(hi - v) * 100]], fmt="o", ms=8, color=col,
                    elinewidth=2, capsize=0, mec="white", mew=1.2)
        ax.text(v * 100, i - 0.28, f"{v * 100:.0f}%", ha="center", fontsize=8.5, color=TEXT)
    ax.set_yticks([0, 1], [r[0] for r in rows], fontsize=8.5, color=TEXT)
    ax.set_ylim(1.6, -0.7)
    ax.set_xlim(0, 100)
    ax.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:.0f}%"))
    _style(ax)
    ax.set_xlabel("% of sentences written in Arabic script (95% CI, bootstrap over posts)", fontsize=8.5, color=TEXT2)
    la = e.get("within_post_length_adjusted", {})
    gone = bool(la) and la["ci95"][0] <= 0 <= la["ci95"][1]
    fig.suptitle("Feeling sentences look more Arabic, but the gap disappears with sentence length held fixed" if gone
                 else "Within mixed-script distress posts, which sentences are in Arabic script?",
                 x=0.01, ha="left", fontsize=10.5, color=TEXT, fontweight="bold")
    adj_txt = (f"\nHolding sentence length fixed (post fixed effects): {la['estimate'] * 100:+.0f} points "
               f"[{la['ci95'][0] * 100:+.0f}, {la['ci95'][1] * 100:+.0f}]." if la else "")
    ax.set_title(f"{e['n_posts']} distress posts, {e['n_sentences']:,} sentences. Raw within-post difference "
                 f"{w['estimate'] * 100:+.0f} points [{w['ci95'][0] * 100:+.0f}, {w['ci95'][1] * 100:+.0f}]."
                 f"{adj_txt} Feeling judgements are LLM-assisted.", loc="left", fontsize=7.4, color=TEXT2)
    fig.tight_layout()
    fig.savefig(FIGURES / "fig5_sentence_script_choice.png", facecolor="white")
    plt.close(fig)


def fig_validation():
    import json
    pg, pe = TABLES / "C_gold_agreement.json", TABLES / "C_llm_error_rates.csv"
    if not (pg.exists() and pe.exists()):
        return
    g = json.loads(pg.read_text(encoding="utf-8"))
    er = pd.read_csv(pe)
    groups = ["English", "Arabic", "Mixed/Arabizi"]
    kl = g["kappa_by_language_group"]
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(10, 3.6), dpi=200)
    k = [kl[x]["kappa"] for x in groups]
    a1.errorbar(range(3), k, yerr=[[kl[x]["kappa"] - kl[x]["ci_low"] for x in groups], [kl[x]["ci_high"] - kl[x]["kappa"] for x in groups]],
                fmt="o", ms=7, color=C1, elinewidth=1.8, capsize=0, mec="white", mew=1.2)
    a1.set_xticks(range(3), [f"{x}\n(n={kl[x]['n']})" for x in groups], fontsize=8, color=TEXT)
    a1.set_ylim(0, 1)
    a1.set_title("A. LLM vs your labels: Cohen's kappa (95% CI)", loc="left", fontsize=9, color=TEXT)
    e = er[er["by"] == "lang_group"].set_index("group").reindex(groups)
    for i, (col, name, c) in enumerate([("miss_rate", "Missed distress", C2), ("false_alarm_rate", "False alarm", NEUTRAL)]):
        a2.plot(np.arange(3) + (i - 0.5) * 0.18, e[col] * 100, "o", ms=7, color=c, mec="white", mew=1.2, label=name)
    a2.set_xticks(range(3), groups, fontsize=8, color=TEXT)
    a2.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:.0f}%"))
    a2.set_ylim(0, 50)
    a2.legend(frameon=False, fontsize=7.5, loc="upper left", labelcolor=TEXT)
    a2.set_title("B. LLM errors against your labels", loc="left", fontsize=9, color=TEXT)
    for ax in (a1, a2):
        ax.spines[["top", "right"]].set_visible(False)
        ax.spines[["left", "bottom"]].set_color(GRID)
        ax.tick_params(colors=TEXT2, labelsize=8, length=0)
        ax.grid(axis="y", color=GRID, lw=0.8)
        ax.set_axisbelow(True)
    worst = min(groups, key=lambda x: kl[x]["kappa"])
    fig.suptitle(f"Validation: LLM vs the author's labels, by language (lowest agreement on "
                 f"{worst.replace('Mixed/Arabizi', 'mixed-language')} posts)",
                 x=0.01, ha="left", fontsize=11, color=TEXT, fontweight="bold")
    fig.text(0.01, 0.005, f"{g['n_gold']} posts labelled by the author; distress = loneliness or other distress. Small groups: "
             "read intervals, not points.", fontsize=7.2, color=TEXT2)
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    fig.savefig(FIGURES / "fig6_validation.png", facecolor="white")
    plt.close(fig)


def main():
    fig_cs_two_panel()
    fig_validation()
    fig_sentences()
    fig_cs("A_cs_by_lexicon_group.csv", ["loneliness_lexicon", "distress_lexicon", "other"],
           "Code-switching by lexicon group (all text posts)",
           "Groups defined by the trilingual lexicon only; author-cluster bootstrap 95% CIs",
           "figA_codeswitching_by_lexicon_group.png")
    fig_model_gap()
    fig_time()
    fig_themes()
    print("figures written:", sorted(p.name for p in FIGURES.glob("*.png")))


if __name__ == "__main__":
    main()
