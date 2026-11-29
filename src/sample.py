"""Stage 4: draw the stratified labelling samples.

  llm_sample  (~1,500 posts): labelled by an LLM (LLM-assisted "silver" labels)
  gold subset (200 posts, nested in llm_sample): labelled by the author by hand (gold labels)

Strata = lexicon status x language group, so that loneliness/distress posts and mixed / Arabic posts
are numerous enough to analyse. Each post carries an inverse-probability weight (N_stratum / n_stratum)
so that weighted estimates refer to the whole analysis corpus. At most 2 posts per author (by hashed
author id) enter the sample. The gold subset is drawn WITHOUT looking at any LLM output.

Outputs (local only; they contain post text):
  data/processed/llm_sample.parquet
  data/labeling/manual_labels_200.csv     <- the sheet to fill in (or use label_tool.html)
  data/labeling/label_tool.html           <- offline, keyboard-driven labelling page
  data/labeling/manual_key.parquet        <- maps item numbers to sample ids (no text)
Committed: results/tables/sample_design.csv (stratum sizes and weights only)
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd

from .paths import LABELING, PROCESSED, ROOT, TABLES

SEED = 20261128
LEX_ORDER = ["L_core", "D_core", "broad_only", "no_hit"]
LANG_ORDER = ["English", "Arabic", "Mixed/Arabizi"]
LLM_TARGET = {"L_core": 420, "D_core": 420, "broad_only": 330, "no_hit": 330}     # 1,500 in total
GOLD_TARGET = {"L_core": 60, "D_core": 50, "broad_only": 40, "no_hit": 50}        # 200 in total
MAX_PER_AUTHOR = 2
SHEET_CHARS = 1500


# The sample was drawn with lexicon v1, whose L11 pattern also matched الوحيد ("the only"). To reproduce the
# same sample after the fix, v1 "core loneliness" = v2 core loneliness OR the old L11 pattern (v2-L11 is a
# subset of v1-L11; nothing else changed between the two versions).
_V1_L11 = None


def _v1_l11(text: str) -> bool:
    global _V1_L11
    import re
    from .lexicon import PLACEHOLDERS, normalize
    if _V1_L11 is None:
        p = "{B}{P}وحيد(?:ه|ين)?{E}"
        for k, v in PLACEHOLDERS.items():
            p = p.replace(k, v)
        _V1_L11 = re.compile(p)
    return bool(_V1_L11.search(normalize(text)))


def lex_status(df: pd.DataFrame) -> pd.Series:
    l_core_v1 = df["lex_L_core"] | df["text"].map(_v1_l11)
    return np.select([l_core_v1, df["lex_D_core"], df["lex_L_broad"] | df["lex_D_broad"]],
                     ["L_core", "D_core", "broad_only"], "no_hit")


def allocate(pop: pd.Series, total: int) -> dict:
    """Split `total` as evenly as possible across language groups, capped by availability."""
    alloc = {g: 0 for g in pop.index}
    remaining = total
    groups = [g for g in pop.index if pop[g] > 0]
    while remaining > 0 and groups:
        share = max(1, remaining // len(groups))
        for g in list(groups):
            take = min(share, pop[g] - alloc[g], remaining)
            alloc[g] += take
            remaining -= take
            if alloc[g] >= pop[g]:
                groups.remove(g)
            if remaining == 0:
                break
    return alloc


def draw(frame: pd.DataFrame, n: int, rng) -> pd.DataFrame:
    """Random draw with at most MAX_PER_AUTHOR posts per author."""
    order = frame.sample(frac=1, random_state=int(rng.integers(1 << 31)))
    seen, keep = {}, []
    for idx, a in zip(order.index, order["author_hash"].fillna("NA")):
        if a != "NA" and seen.get(a, 0) >= MAX_PER_AUTHOR:
            continue
        seen[a] = seen.get(a, 0) + 1
        keep.append(idx)
        if len(keep) >= n:
            break
    return frame.loc[keep]


def main(force: bool = False, dry_run: bool = False):
    """Draw the samples. An existing sample is never overwritten unless force=True, because the LLM labels,
    the manual-labelling sheet and its key all refer to it."""
    if (PROCESSED / "llm_sample.parquet").exists() and not (force or dry_run):
        print("llm_sample.parquet exists; keeping it (labels refer to it). Use force=True to redraw.")
        return
    rng = np.random.default_rng(SEED)
    sub = pd.read_parquet(PROCESSED / "submissions_tagged.parquet")
    c = sub[sub["in_corpus"]].copy()
    c["lex_status"] = lex_status(c)
    c["stratum"] = c["lex_status"] + "|" + c["lang_group"]

    parts, design = [], []
    for ls in LEX_ORDER:
        pop = c[c["lex_status"] == ls]["lang_group"].value_counts().reindex(LANG_ORDER, fill_value=0)
        alloc = allocate(pop, LLM_TARGET[ls])
        for g in LANG_ORDER:
            fr = c[(c["lex_status"] == ls) & (c["lang_group"] == g)]
            s = draw(fr, alloc[g], rng)
            s = s.assign(weight=len(fr) / max(len(s), 1))
            parts.append(s)
            design.append(dict(lex_status=ls, lang_group=g, N_population=len(fr), n_llm_sample=len(s),
                               weight=round(len(fr) / max(len(s), 1), 3)))
    samp = pd.concat(parts)
    samp = samp.sample(frac=1, random_state=SEED).reset_index().rename(columns={"index": "doc"})
    samp.insert(0, "sample_id", np.arange(1, len(samp) + 1))

    # Gold subset, nested in the LLM sample, drawn by the same strata.
    gold_parts = []
    for ls in LEX_ORDER:
        pool = samp[samp["lex_status"] == ls]
        pop = pool["lang_group"].value_counts().reindex(LANG_ORDER, fill_value=0)
        alloc = allocate(pop, GOLD_TARGET[ls])
        for g in LANG_ORDER:
            fr = pool[pool["lang_group"] == g]
            gold_parts.append(fr.sample(min(alloc[g], len(fr)), random_state=int(rng.integers(1 << 31))))
    gold = pd.concat(gold_parts)
    samp["in_gold"] = samp["sample_id"].isin(gold["sample_id"])
    # weight of a gold item = N_stratum / n_gold_stratum (strata = lex_status x lang_group)
    n_gold = samp[samp["in_gold"]].groupby("stratum")["sample_id"].count()
    N_pop = c["stratum"].value_counts()
    samp["gold_weight"] = np.where(samp["in_gold"], samp["stratum"].map(N_pop) / samp["stratum"].map(n_gold), np.nan)

    keep_cols = ["sample_id", "doc", "text", "year", "lang_group", "lex_status", "stratum", "weight",
                 "in_gold", "gold_weight", "author_hash", "n_lang", "n_en", "n_ar", "n_az", "mixed_any",
                 "mixed_2tok", "has_az", "has_ar", "switch_per100", "lex_ids", "lex_L_forms", "lex_D_forms"]
    if dry_run:
        return samp[keep_cols]
    samp[keep_cols].to_parquet(PROCESSED / "llm_sample.parquet", index=False)

    d = pd.DataFrame(design)
    gd = samp[samp["in_gold"]].groupby(["lex_status", "lang_group"])["sample_id"].count().rename("n_gold")
    d = d.merge(gd.reset_index(), on=["lex_status", "lang_group"], how="left").fillna({"n_gold": 0})
    d.to_csv(TABLES / "sample_design.csv", index=False)
    print(d.to_string())
    write_manual_sheet(samp[samp["in_gold"]])


def write_manual_sheet(gold: pd.DataFrame):
    """The labelling sheet: shuffled, numbered 1..200, no strata / lexicon / language info shown."""
    sheet_path = LABELING / "manual_labels_200.csv"
    if sheet_path.exists():
        print(f"{sheet_path} exists; not overwriting (delete it to regenerate).")
        return
    g = gold.sample(frac=1, random_state=SEED + 1).reset_index(drop=True)
    g["item"] = np.arange(1, len(g) + 1)
    txt = g["text"].str.slice(0, SHEET_CHARS)
    g[["item", "sample_id"]].to_parquet(LABELING / "manual_key.parquet", index=False)
    sheet = pd.DataFrame({"item": g["item"], "text": txt, "label": "", "unsure": "", "notes": ""})
    sheet.to_csv(sheet_path, index=False, encoding="utf-8-sig")
    tpl = (ROOT / "src" / "label_tool_template.html").read_text(encoding="utf-8")
    items = [{"item": int(i), "text": t} for i, t in zip(sheet["item"], sheet["text"])]
    html = tpl.replace("/*__ITEMS__*/[]", json.dumps(items, ensure_ascii=False))
    (LABELING / "label_tool.html").write_text(html, encoding="utf-8")
    print(f"wrote {sheet_path} and label_tool.html ({len(sheet)} items)")


if __name__ == "__main__":
    main()
