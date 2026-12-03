"""Agreement, hand-off and calibration metrics."""
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.metrics import f1_score

from . import config

COVERAGES = np.round(np.arange(0.1, 1.0001, 0.05), 2)


def kripp_alpha(a, b):
    """Krippendorff's alpha, interval metric, two coders, no missing values.
    alpha = 1 - D_o / D_e, with D_o = 2 * sum((a-b)^2) / N and D_e = 2 * SS / (N-1) over all N = 2n values."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    values = np.concatenate([a, b])
    n = len(values)
    ss = np.sum((values - values.mean()) ** 2)
    if n < 4 or ss == 0:
        return np.nan
    return 1 - (2 * np.sum((a - b) ** 2) / n) / (2 * ss / (n - 1))


def agreement(gold, pred):
    gold, pred = np.asarray(gold, float), np.asarray(pred, float)
    return {"n": len(gold), "alpha": kripp_alpha(gold, pred), "spearman": spearmanr(gold, pred).statistic if pred.std() > 0 else np.nan,
            "mae": np.abs(gold - pred).mean(), "f1_pos": f1_score(gold > config.MIDPOINT, pred > config.MIDPOINT, zero_division=0)}


def paired_alpha_diff(gold, a, b, n_boot=2000, seed=0):
    """alpha(a) - alpha(b) with a 95% interval from paired bootstrap resamples of posts."""
    gold, a, b = (np.asarray(v, float) for v in (gold, a, b))
    rng = np.random.default_rng(seed)
    diffs = [kripp_alpha(gold[i], a[i]) - kripp_alpha(gold[i], b[i])
             for i in (rng.integers(0, len(gold), len(gold)) for _ in range(n_boot))]
    lo, hi = np.percentile(diffs, [2.5, 97.5])
    return {"diff": kripp_alpha(gold, a) - kripp_alpha(gold, b), "lo": lo, "hi": hi}


def risk_coverage(gold, pred, conf):
    """Mean absolute error on the most confident share of the posts; the rest goes to a human."""
    err, conf = np.abs(np.asarray(gold, float) - np.asarray(pred, float)), np.asarray(conf, float)
    err = err[np.argsort(-conf, kind="stable")]
    return pd.DataFrame([{"coverage": c, "mae": err[:max(int(round(c * len(err))), 1)].mean()} for c in COVERAGES])


def aurc(gold, pred, conf):
    """Area under the risk-coverage curve, divided by the coverage range: the average error of the kept codes."""
    curve = risk_coverage(gold, pred, conf)
    return float(np.trapezoid(curve["mae"], curve["coverage"]) / (curve["coverage"].max() - curve["coverage"].min()))


def gap_closed(gold, pred, conf):
    """0 = no better than a random order, 1 = as good as ordering the posts by their true error."""
    err = np.abs(np.asarray(gold, float) - np.asarray(pred, float))
    return (err.mean() - aurc(gold, pred, conf)) / (err.mean() - aurc(gold, pred, -err))


def ece(y_true, p, bins=10):
    """Expected calibration error for a binary outcome."""
    y_true, p = np.asarray(y_true, float), np.asarray(p, float)
    which = np.clip(np.digitize(p, np.linspace(0, 1, bins + 1)[1:-1]), 0, bins - 1)
    return sum((which == b).mean() * abs(y_true[which == b].mean() - p[which == b].mean()) for b in np.unique(which))
