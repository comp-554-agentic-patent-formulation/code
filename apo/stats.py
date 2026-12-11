"""Small statistics helpers: bootstrap CIs, AUC, paired differences, length-controlled odds ratios."""

from __future__ import annotations

import numpy as np


def bootstrap_mean_ci(x, n_boot=5000, seed=0, alpha=0.05):
    x = np.asarray([v for v in x if v is not None and not np.isnan(v)], dtype=float)
    if len(x) == 0:
        return float("nan"), float("nan"), float("nan")
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(x), size=(n_boot, len(x)))
    means = x[idx].mean(axis=1)
    return float(x.mean()), float(np.quantile(means, alpha / 2)), float(np.quantile(means, 1 - alpha / 2))


def auc(y, s) -> float:
    from sklearn.metrics import roc_auc_score

    y = np.asarray(y)
    if len(set(y.tolist())) < 2:
        return float("nan")
    return float(roc_auc_score(y, s))


def auc_ci(y, s, n_boot=2000, seed=0, alpha=0.05):
    y, s = np.asarray(y), np.asarray(s, dtype=float)
    point = auc(y, s)
    rng = np.random.default_rng(seed)
    vals = []
    for _ in range(min(n_boot, 2000)):
        i = rng.integers(0, len(y), len(y))
        if len(set(y[i].tolist())) == 2:
            vals.append(auc(y[i], s[i]))
    if not vals:
        return point, float("nan"), float("nan")
    return point, float(np.quantile(vals, alpha / 2)), float(np.quantile(vals, 1 - alpha / 2))


def logit_or(y, x, control) -> dict:
    """Odds ratio per SD of x from a logistic regression y ~ z(x) + z(control)."""
    import statsmodels.api as sm

    x = (np.asarray(x, float) - np.mean(x)) / (np.std(x) or 1)
    c = (np.asarray(control, float) - np.mean(control)) / (np.std(control) or 1)
    X = sm.add_constant(np.column_stack([x, c]))
    try:
        res = sm.Logit(np.asarray(y), X).fit(disp=0)
        b, se = res.params[1], res.bse[1]
        return {"or": float(np.exp(b)), "ci": [float(np.exp(b - 1.96 * se)), float(np.exp(b + 1.96 * se))],
                "p": float(res.pvalues[1])}
    except Exception as err:  # perfect separation etc.
        return {"error": str(err)}
