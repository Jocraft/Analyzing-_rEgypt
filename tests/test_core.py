"""Unit tests on synthetic strings only (no data needed): tagger rules, metrics, lexicon, statistics."""
import numpy as np
import pytest

from src.langtag import AFFINITY_FILE, Tagger, cs_metrics, first_pass, tokenize
from src.lexicon import Lexicon, normalize
from src.stats import cohen_kappa, group_means, wilson


@pytest.mark.parametrize("tok,expected", [
    ("3ayez", "AZ"), ("ma3lesh", "AZ"), ("7aga", "AZ"), ("la2", "AZ"), ("ya3ni", "AZ"), ("share3", "AZ"),
    ("3rd", "OTH"), ("5k", "OTH"), ("90s", "OTH"), ("ps4", "OTH"), ("2am", "OTH"),
    ("le2", "OTH"), ("covid19", "OTH"),
    ("keda", "AZ"), ("habibi", "AZ"), ("ahmed", "OTH"), ("mesh", "AMB"), ("ana", "AMB"),
    ("will", "UNK"), ("full", "UNK"), ("all", "UNK"), ("awyyy", "AZ"),
])
def test_first_pass(tok, expected):
    assert first_pass(tok) == expected


@pytest.mark.skipif(not AFFINITY_FILE.exists(), reason="needs the corpus-derived word table (local data)")
@pytest.mark.parametrize("tok", ["cat6", "edit2", "2plus"])
def test_english_alnum_needs_corpus_table(tok):
    assert first_pass(tok) == "OTH"


def test_tokenize_scripts():
    toks = tokenize("انا مش عارف, I don't know 3ashan keda")
    scripts = [s for _, s in toks]
    assert scripts[:3] == ["ar", "ar", "ar"] and "lat" in scripts
    assert ("don't", "lat") in toks


def test_cs_metrics():
    m = cs_metrics(["EN", "EN", "AR", "AR", "EN", "OTH", "AZ"])
    assert m["n_lang"] == 6 and m["switches"] == 3 and m["mixed_any"] and m["mixed_2tok"]
    assert m["lang_group"] == "Mixed/Arabizi"
    mono = cs_metrics(["EN"] * 40 + ["AR"])
    assert mono["lang_group"] == "English" and mono["mixed_any"] and not mono["mixed_2tok"]


def test_tagger_context_resolution():
    _, labels = Tagger(affinity={}).tag("ana 3ayez a3raf 7aga")
    assert labels[0] == "AZ"          # ambiguous 'ana' takes its Arabizi neighbours' label
    _, labels = Tagger(affinity={}).tag("ana is a common name in many countries")
    assert labels[0] == "EN"


def test_normalize_arabic():
    assert normalize("وحيييييدة") == "وحيده"
    assert normalize("أنا إلى") == "انا الي"


@pytest.mark.parametrize("text,ids", [
    ("I feel so lonely lately", {"L01"}),
    ("no one to talk to", {"L03"}),
    ("انا وحيد جدا", {"L11"}),
    ("مخرجي الوحيد", set()),           # "my only way out": must NOT count as loneliness (v2 fix)
    ("ana m5no2 awy", {"D16"}),
    ("انا مكتئب", {"D08"}),
    ("mafeesh 7ad by7ases beya", {"L21"}),
])
def test_lexicon(text, ids):
    assert set(Lexicon().match(text)) >= ids
    if not ids:
        assert not any(i.startswith("L") for i in Lexicon().match(text))


def test_stats():
    assert cohen_kappa(["a", "b", "a"], ["a", "b", "a"]) == pytest.approx(1.0)
    lo, hi = wilson(5, 10)
    assert 0.2 < lo < 0.5 < hi < 0.8
    r = group_means(np.r_[np.ones(50), np.zeros(50)], np.r_[["x"] * 50, ["y"] * 50], ref="y", B=200)
    x = r.set_index("group").loc["x"]
    assert x["mean"] == 1.0 and x["diff_vs_ref"] == 1.0
