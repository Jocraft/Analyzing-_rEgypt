"""Small, dependency-light statistics helpers (numpy / scikit-learn only)."""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

B_DEFAULT = 2000


def wilson(k: float, n: float, z: float = 1.96) -> tuple[float, float]:
    if n == 0:
        return (np.nan, np.nan)
    p = k / n
    den = 1 + z * z / n
    c = (p + z * z / (2 * n)) / den
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return (max(0.0, c - h), min(1.0, c + h))


def _cluster_weights(clusters: np.ndarray, B: int, rng) -> np.ndarray:
    """B x n matrix of bootstrap multiplicities obtained by resampling whole clusters."""
    codes, uniq = pd.factorize(pd.Series(clusters).fillna("__nan__").astype(str)
                               .where(~pd.Series(clusters).isna(), pd.Series(np.arange(len(clusters))).astype(str)))
    K = len(uniq)
    counts = rng.multinomial(K, np.full(K, 1.0 / K), size=B)      # B x K
    return counts[:, codes]                                         # B x n


def group_means(values, groups, weights=None, clusters=None, B: int = B_DEFAULT, seed: int = 0,
                strata=None, ref: str | None = None) -> pd.DataFrame:
    """Weighted mean of `values` per group with bootstrap 95% CIs, plus differences vs `ref`.

    clusters: resample whole clusters (e.g. authors) -> cluster bootstrap.
    strata:   resample within strata (stratified sample design); used instead of clusters.
    """
    rng = np.random.default_rng(seed)
    v = np.asarray(values, dtype=float)
    g = np.asarray(groups)
    w = np.ones_like(v) if weights is None else np.asarray(weights, dtype=float)
    labels = [x for x in pd.unique(g) if pd.notna(x)]
    if strata is not None:
        s = np.asarray(strata)
        M = np.zeros((B, len(v)))
        for st in pd.unique(s):
            idx = np.flatnonzero(s == st)
            draws = rng.integers(0, len(idx), size=(B, len(idx)))
            for b in range(B):
                np.add.at(M[b], idx[draws[b]], 1)
    elif clusters is not None:
        M = _cluster_weights(np.asarray(clusters, dtype=object), B, rng)
    else:
        M = rng.multinomial(len(v), np.full(len(v), 1.0 / len(v)), size=B)
    rows = {}
    boot = {}
    for lab in labels:
        m = (g == lab)
        wl = w * m
        point = np.sum(wl * v) / np.sum(wl)
        bw = M * wl
        with np.errstate(invalid="ignore", divide="ignore"):
            bs = (bw @ v) / bw.sum(axis=1)
        boot[lab] = bs
        rows[lab] = dict(group=lab, n=int(m.sum()), mean=point,
                         ci_low=np.nanquantile(bs, .025), ci_high=np.nanquantile(bs, .975))
    out = pd.DataFrame(rows.values())
    if ref is not None and ref in boot:
        for lab in labels:
            if lab == ref:
                continue
            d = boot[lab] - boot[ref]
            out.loc[out["group"] == lab, "diff_vs_ref"] = rows[lab]["mean"] - rows[ref]["mean"]
            out.loc[out["group"] == lab, "diff_ci_low"] = np.nanquantile(d, .025)
            out.loc[out["group"] == lab, "diff_ci_high"] = np.nanquantile(d, .975)
            out.loc[out["group"] == lab, "p_boot_two_sided"] = min(1.0, 2 * min(np.mean(d <= 0), np.mean(d >= 0)))
        out["ref"] = ref
    return out


def adjusted_logit(y, x_main, covars: pd.DataFrame, weights=None, clusters=None, strata=None,
                   B: int = 500, seed: int = 0) -> dict:
    """Weighted logistic regression y ~ x_main + covars; returns the odds ratio of x_main with a
    bootstrap 95% CI (cluster or stratified resampling)."""
    rng = np.random.default_rng(seed)
    y = np.asarray(y, dtype=int)
    X = np.column_stack([np.asarray(x_main, dtype=float), covars.to_numpy(dtype=float)])
    w = np.ones(len(y)) if weights is None else np.asarray(weights, dtype=float)

    def fit(mult):
        ww = w * mult
        keep = ww > 0
        if len(np.unique(y[keep])) < 2:
            return np.nan
        m = LogisticRegression(penalty=None, max_iter=2000).fit(X[keep], y[keep], sample_weight=ww[keep])
        return m.coef_[0][0]

    point = fit(np.ones(len(y)))
    if strata is not None:
        s = np.asarray(strata)
        bs = []
        for _ in range(B):
            mult = np.zeros(len(y))
            for st in pd.unique(s):
                idx = np.flatnonzero(s == st)
                np.add.at(mult, idx[rng.integers(0, len(idx), len(idx))], 1)
            bs.append(fit(mult))
    else:
        M = (_cluster_weights(np.asarray(clusters, dtype=object), B, rng) if clusters is not None
             else rng.multinomial(len(y), np.full(len(y), 1.0 / len(y)), size=B))
        bs = [fit(M[b]) for b in range(B)]
    bs = np.asarray(bs)
    return dict(odds_ratio=float(np.exp(point)), ci_low=float(np.exp(np.nanquantile(bs, .025))),
                ci_high=float(np.exp(np.nanquantile(bs, .975))), n=int(len(y)), B=B)


def cohen_kappa(a, b, labels=None) -> float:
    a, b = np.asarray(a), np.asarray(b)
    labels = labels or sorted(set(a) | set(b))
    n = len(a)
    po = np.mean(a == b)
    pe = sum((np.sum(a == l) / n) * (np.sum(b == l) / n) for l in labels)
    return float((po - pe) / (1 - pe)) if pe < 1 else np.nan


def kappa_ci(a, b, labels=None, B: int = B_DEFAULT, seed: int = 0) -> dict:
    rng = np.random.default_rng(seed)
    a, b = np.asarray(a), np.asarray(b)
    k = cohen_kappa(a, b, labels)
    bs = []
    for _ in range(B):
        i = rng.integers(0, len(a), len(a))
        bs.append(cohen_kappa(a[i], b[i], labels))
    return dict(kappa=k, ci_low=float(np.nanquantile(bs, .025)), ci_high=float(np.nanquantile(bs, .975)),
                n=int(len(a)), raw_agreement=float(np.mean(a == b)))
