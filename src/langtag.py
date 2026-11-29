"""Transparent token-level language/script tagger for r/Egypt text.

Every word token gets one of four labels:
  AR   Arabic script (any Arabic-script word; on r/Egypt this is almost always Egyptian Arabic or MSA)
  EN   English (Latin script)
  AZ   Franco-Arabic / Arabizi (Egyptian Arabic written in Latin letters and digits: 3ayez, ma3lesh, keda)
  OTH  not counted toward any language: proper names, alphanumerics such as 5k, 3rd, ps4, 90s

How a Latin-script token is labelled (first matching rule wins):
  1. English alphanumeric patterns (ordinals, decades, units, model numbers, leetspeak) -> OTH
  2. Arabizi digit rule: a digit from {2,3,5,6,7,8,9} used as a letter (between letters, or at the
     start/end of a word with >= 2 letters including a vowel), no two consecutive digits -> AZ
  3. Curated Arabizi lexicon (src/lexicons/arabizi_words.txt) -> AZ
  4. Latin proper-name gazetteer (src/lexicons/latin_names.txt) -> OTH
  5. Curated ambiguous list (src/lexicons/arabizi_ambiguous.txt; e.g. "ana", "el", "ya") -> context
  6. Frequent words (>= MIN_COUNT occurrences in the corpus): corpus-derived "Arabizi affinity",
     i.e. the share of a word's occurrences that have a rule-2/3 Arabizi token within +-5 tokens.
     Affinity >= AFF_HI -> AZ; affinity < AFF_LO -> EN (the word essentially never occurs near
     Arabizi). In between (mostly Arabic-origin words used inside English sentences, e.g. food,
     institutions, greetings, mixed with English words such as "lyrics"), a character 1-4-gram
     Naive Bayes model trained on the two confident groups decides from spelling alone.
  7. Anything else (rare words) -> context
Context resolution: majority of resolved EN/AZ labels within +-4 tokens, then the post-level
majority; with no Latin context at all, ambiguous forms become AZ in posts that contain Arabic
script and EN otherwise, and rare words become EN.
"""
from __future__ import annotations

import re
from collections import Counter
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd

from .paths import LEXICONS, PROCESSED, TABLES

AR_LETTERS = "ء-غف-يٱ-ۓۺ-ۿﭐ-﷿ﹰ-ﻼ"
AR_MARKS = "ً-ٰٟـ"
TOKEN_RE = re.compile(
    rf"[{AR_LETTERS}{AR_MARKS}]*[{AR_LETTERS}][{AR_LETTERS}{AR_MARKS}]*"
    r"|[A-Za-z0-9]+(?:['’][A-Za-z0-9]+)*"
)
HAS_LATIN_LETTER = re.compile(r"[a-z]")
REPEAT3 = re.compile(r"(.)\1{2,}")
REPEAT2 = re.compile(r"(.)\1+")

# number + English unit/ordinal suffix: 3rd, 5k, 90s, 2am, 4gb ... (never Arabizi)
EN_ALNUM = re.compile(
    r"^\d+(?:st|nd|rd|th|s|'s|k|m|b|bn|x|g|p|gb|mb|tb|kb|mbps|gbps|kbps|hz|ghz|mhz|km|kg|cm|mm|ml|"
    r"am|pm|d|t|egp|le|usd|w|v|mah|fps|hp|cc|l|lbs|mg|min|mins|hr|hrs|h|yo|yrs|y|mo)$"
    r"|^(?:le|egp|usd|eur|sar|aed|kwd)\d+$"   # currency + amount: le2, egp5
)
AZ_DIGITS = "2356789"
AZ_DIGIT_RE = re.compile(
    rf"[a-z][{AZ_DIGITS}]'?[a-z]"            # digit used as a letter between letters: ya3ni, ma3lesh
    rf"|^[{AZ_DIGITS}]'?[a-z]*[aeiouy][a-z]*$"  # word-initial: 3ayez, 7aga, 2ana, 5alas
    rf"|^[a-z]*[aeiouy][a-z]*[{AZ_DIGITS}]$"    # word-final: la2, sa7, share3, mawdoo3
)
VOWEL = re.compile(r"[aeiouy]")


def _read_list(name: str) -> set[str]:
    out = set()
    for line in (LEXICONS / name).read_text(encoding="utf-8").splitlines():
        line = line.strip().lower()
        if line and not line.startswith("#"):
            out.add(line)
    return out


AZ_LEX = _read_list("arabizi_words.txt")
AMBIG = _read_list("arabizi_ambiguous.txt")
NAMES = _read_list("latin_names.txt")
EN_EXC = _read_list("english_alnum_exceptions.txt")
SINGLE_EN = {"a", "i", "u", "r"}

AFFINITY_FILE = PROCESSED / "tagger_affinity_lexicon.tsv"   # local: full word list (may contain rare names)
MIN_COUNT = 20
AFF_HI = 0.40   # >= this share of occurrences near confident Arabizi -> AZ
AFF_LO = 0.03   # < this -> EN


def norm_latin(tok: str) -> str:
    return tok.lower().replace("’", "'").strip("'")


def _lex_lookup(w: str, lex: set[str]) -> bool:
    """Exact match, else match after shortening letter runs of length >= 3 (awyyy -> awyy / awy).
    Runs of exactly two letters are never collapsed (otherwise 'will' -> 'wil', 'all' -> 'al')."""
    if w in lex:
        return True
    if REPEAT3.search(w):
        return REPEAT3.sub(r"\1\1", w) in lex or REPEAT3.sub(r"\1", w) in lex
    return False


def is_az_digit(w: str) -> bool:
    if not re.search(r"\d", w) or re.search(r"\d\d", w):
        return False
    if w in EN_EXC or EN_ALNUM.match(w):
        return False
    letters = re.sub(r"[^a-z]", "", w)
    if len(letters) < 2 or not VOWEL.search(letters):
        return False
    return bool(AZ_DIGIT_RE.search(w))


_FREQ_EN: set[str] | None = None


def _english_chunks(w: str) -> bool:
    """True if every letter chunk of a digit-bearing token (len >= 3) is a frequent English word,
    e.g. cat6, edit2, 2plus, flat6labs -> not Arabizi. Uses the affinity lexicon (EN, >= 100 uses)."""
    global _FREQ_EN
    if _FREQ_EN is None:
        _FREQ_EN = set()
        if AFFINITY_FILE.exists():
            a = pd.read_csv(AFFINITY_FILE, sep="	", keep_default_na=False)
            _FREQ_EN = set(a[(a["label"] == "EN") & (a["n"] >= 100)]["word"])
    chunks = [c for c in re.split(r"[\d']+", w) if len(c) >= 3]
    return bool(chunks) and all(c in _FREQ_EN for c in chunks)


@lru_cache(maxsize=None)
def first_pass(w: str) -> str:
    """Label from the token form alone: AZ / OTH / EN / AMB / UNK (affinity applied later)."""
    if not HAS_LATIN_LETTER.search(w):
        return "OTH"
    if w in NAMES:
        return "OTH"
    if _lex_lookup(w, AZ_LEX):
        return "AZ"
    if re.search(r"\d", w):
        if is_az_digit(w) and not _english_chunks(w):
            return "AZ"
        return "OTH"
    if _lex_lookup(w, NAMES):
        return "OTH"
    if _lex_lookup(w, AMBIG):
        return "AMB"
    if len(w) == 1:
        return "EN" if w in SINGLE_EN else "OTH"
    return "UNK"


def tokenize(text: str) -> list[tuple[str, str]]:
    """Return (normalised token, script) pairs; script is 'ar' or 'lat'."""
    out = []
    for m in TOKEN_RE.finditer(text or ""):
        t = m.group(0)
        if "a" <= t[0].lower() <= "z" or t[0].isdigit():
            w = norm_latin(t)
            if HAS_LATIN_LETTER.search(w):
                out.append((w, "lat"))
        else:
            out.append((t, "ar"))
    return out


class Tagger:
    def __init__(self, affinity: dict[str, str] | None = None):
        if affinity is None and AFFINITY_FILE.exists():
            df = pd.read_csv(AFFINITY_FILE, sep="\t", keep_default_na=False)
            df = df[df["label"].isin(["AZ", "EN"])]
            affinity = dict(zip(df["word"], df["label"]))
        self.affinity = affinity or {}

    def label_form(self, w: str) -> str:
        lab = first_pass(w)
        if lab == "UNK":
            return self.affinity.get(w, self.affinity.get(REPEAT3.sub(r"\1\1", w), "UNK"))
        return lab

    def source(self, w: str, script: str, final: str) -> str:
        """Which rule produced the label (for validation / error analysis)."""
        if script == "ar":
            return "arabic_script"
        fp = first_pass(w)
        if fp == "AZ":
            return "digit_rule" if re.search(r"\d", w) else "arabizi_lexicon"
        if fp == "OTH":
            return "alnum_or_name"
        if fp == "EN":
            return "single_letter"
        if fp == "UNK" and self.label_form(w) in ("AZ", "EN"):
            return "affinity"
        return "context"

    def tag_detailed(self, text: str) -> list[tuple[str, str, str, str]]:
        """(token, script, label, rule source) for every token."""
        toks = tokenize(text)
        _, labels = self.tag(text)
        return [(w, s, l, self.source(w, s, l)) for (w, s), l in zip(toks, labels)]

    def tag(self, text: str) -> tuple[list[str], list[str]]:
        toks = tokenize(text)
        labels = ["AR" if s == "ar" else self.label_form(w) for w, s in toks]
        n_en = labels.count("EN")
        n_az = labels.count("AZ")
        has_ar = "AR" in labels
        resolved = list(labels)
        for i, lab in enumerate(labels):
            if lab not in ("AMB", "UNK"):
                continue
            win = labels[max(0, i - 4): i] + labels[i + 1: i + 5]
            e, a = win.count("EN"), win.count("AZ")
            if a > e:
                resolved[i] = "AZ"
            elif e > a:
                resolved[i] = "EN"
            elif n_az > n_en:
                resolved[i] = "AZ"
            elif n_en > n_az:
                resolved[i] = "EN"
            else:
                resolved[i] = "AZ" if (lab == "AMB" and has_ar) else "EN"
        return [w for w, _ in toks], resolved


LANGS = ("EN", "AR", "AZ")


def cs_metrics(labels: list[str]) -> dict:
    """Code-switching metrics for one text, from its token labels."""
    seq = [l for l in labels if l in LANGS]
    c = Counter(seq)
    n_lang = len(seq)
    switches = sum(1 for a, b in zip(seq, seq[1:]) if a != b)
    present = [l for l in LANGS if c[l] > 0]
    present2 = [l for l in LANGS if c[l] >= 2]
    dom = max(LANGS, key=lambda l: c[l]) if n_lang else None
    dom_share = (c[dom] / n_lang) if n_lang else np.nan
    if n_lang == 0:
        group = "none"
    elif dom_share >= 0.95 and dom == "EN":
        group = "English"
    elif dom_share >= 0.95 and dom == "AR":
        group = "Arabic"
    else:
        group = "Mixed/Arabizi"   # mixed text, or (rarely) Arabizi-dominant text
    return dict(
        n_tokens=len(labels),
        n_lang=n_lang,
        n_en=c["EN"],
        n_ar=c["AR"],
        n_az=c["AZ"],
        n_langs_present=len(present),
        mixed_any=len(present) >= 2,          # >= 1 token from each of >= 2 languages
        mixed_2tok=len(present2) >= 2,        # robustness: >= 2 tokens from each
        has_az=c["AZ"] > 0,
        has_ar=c["AR"] > 0,
        has_en=c["EN"] > 0,
        switches=switches,
        switch_per100=(100.0 * switches / n_lang) if n_lang else 0.0,
        dominant=dom,
        dominant_share=dom_share,
        lang_group=group,
    )


# ---------------------------------------------------------------------------------------------
# Building the corpus-derived affinity lexicon (rule 6)
# ---------------------------------------------------------------------------------------------

def _english_stopwords() -> set[str]:
    """NLTK's English stopword list (local nltk_data), minus forms that are also Arabizi."""
    candidates = [Path.home() / "AppData/Roaming/nltk_data/corpora/stopwords/english",
                  Path.home() / "nltk_data/corpora/stopwords/english"]
    for p in candidates:
        if p.exists():
            words = {w.strip() for w in p.read_text(encoding="utf-8").splitlines() if w.strip()}
            break
    else:  # fallback: a short built-in list
        words = set("""i me my myself we our ours you your he him his she her it its they them their what which who
        whom this that these those am is are was were be been being have has had having do does did doing a an the and
        but if or because as until while of at by for with about against between into through during before after above
        below to from up down in out on off over under again further then once here there when where why how all any
        both each few more most other some such no nor not only own same so than too very can will just don should now""".split())
    return {w for w in words if "'" not in w and len(w) > 1 and w not in AMBIG and w not in AZ_LEX}


MIN_AUTHORS = 10   # privacy: a word enters the committed lexicon only if >= 10 distinct authors used it


def build_affinity(texts, window: int = 5) -> pd.DataFrame:
    """Compute per-word Arabizi affinity from (text, author_hash) pairs."""
    occ, hit = Counter(), Counter()
    authors: dict[str, set] = {}
    for text, author in texts:
        toks = tokenize(text)
        if not toks:
            continue
        strong = [s == "lat" and first_pass(w) == "AZ" for w, s in toks]
        if not any(s == "lat" for _, s in toks):
            continue
        idx = np.flatnonzero(strong)
        for i, (w, s) in enumerate(toks):
            if s != "lat":
                continue
            fp = first_pass(w)
            if fp not in ("UNK", "AZ"):
                continue
            occ[w] += 1
            a = authors.setdefault(w, set())
            if author is not None and len(a) < MIN_AUTHORS:
                a.add(author)
            if idx.size:
                near = idx[(idx >= i - window) & (idx <= i + window) & (idx != i)]
                if near.size:
                    hit[w] += 1
    df = pd.DataFrame({"word": list(occ), "n": [occ[w] for w in occ]})
    df["hits"] = df["word"].map(hit).fillna(0).astype(int)
    df["affinity"] = df["hits"] / df["n"]
    df = df[df["n"] >= MIN_COUNT].copy()
    df = df[df["word"].map(lambda w: len(authors.get(w, ())) >= MIN_AUTHORS)].copy()
    df["first_pass"] = df["word"].map(first_pass)

    # Sanity checks of the two cut-offs on the seed lists.
    stop = _english_stopwords()
    lex_aff = df[(df["first_pass"] == "AZ") & df["word"].isin(AZ_LEX)]["affinity"]
    stop_aff = df[df["word"].isin(stop)]["affinity"]

    df = df[df["first_pass"] == "UNK"].copy()
    # CTX = left to the context rule (mid-affinity words that were not curated into a lexicon)
    df["label"] = np.select([df["affinity"] >= AFF_HI, df["affinity"] < AFF_LO], ["AZ", "EN"], "CTX")
    df = df.sort_values("n", ascending=False)
    meta = dict(aff_hi=AFF_HI, aff_lo=AFF_LO, min_count=MIN_COUNT, min_distinct_authors=MIN_AUTHORS, window=window,
                n_by_label=df["label"].value_counts().to_dict(),
                tokens_by_label=df.groupby("label")["n"].sum().to_dict(),
                seed_arabizi_lexicon_share_ge_aff_hi=float((lex_aff >= AFF_HI).mean()),
                seed_arabizi_lexicon_share_ge_aff_lo=float((lex_aff >= AFF_LO).mean()),
                english_stopwords_share_lt_aff_lo=float((stop_aff < AFF_LO).mean()),
                n_seed_arabizi=int(lex_aff.size), n_english_stopwords=int(stop_aff.size))
    return df[["word", "n", "affinity", "label"]].round(4), meta


if __name__ == "__main__":
    # Try the tagger on your own text:  python -m src.langtag "ana mesh 3aref, I feel so tired والله"
    import sys

    tagger = Tagger()
    for text in sys.argv[1:] or [input("text> ")]:
        rows = tagger.tag_detailed(text)
        print("  ".join(f"{w}/{lab}" for w, _, lab, _ in rows))
        _, labels = tagger.tag(text)
        m = cs_metrics(labels)
        print({k: m[k] for k in ("n_en", "n_ar", "n_az", "mixed_any", "switches", "lang_group")})
