"""Turn raw model output into one prediction per post plus uncertainty signals."""
import json

import numpy as np
import pandas as pd

from . import config

SCALE = np.arange(1, 8)


def load_predictions(run_name):
    path = config.RUNS_DIR / run_name / "raw.jsonl"
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
    # One Stanford post had no identifier when the models were run; it cannot be matched to its ratings.
    raw = pd.DataFrame([{"post_id": r["post_id"], "sample": r["sample"], **r["output"]}
                        for r in rows if r["ok"] and r["post_id"]])
    raw = raw.drop_duplicates(["post_id", "sample"], keep="last")  # a repeated request: keep the last answer
    return _from_dist(raw) if f"{config.DIMS[0]}_dist" in raw else _from_samples(raw)


def _from_samples(raw):
    """Per post and dimension, from k sampled answers:
    pred   median, rounded
    mean   mean rating
    std    standard deviation (low = confident)
    agree  share of samples equal to the most frequent one (self-consistency; high = confident)
    vconf  mean stated confidence / 100
    ppos   share of samples above the midpoint"""
    g = raw.groupby("post_id")
    out = {}
    for d in config.DIMS:
        out[f"{d}_pred"] = g[d].median().round().clip(1, 7)
        out[f"{d}_mean"] = g[d].mean()
        out[f"{d}_std"] = g[d].std(ddof=0).fillna(0)
        out[f"{d}_agree"] = g[d].agg(lambda v: v.value_counts().iloc[0] / len(v))
        out[f"{d}_vconf"] = g[f"{d}_confidence"].mean().clip(0, 100) / 100
        out[f"{d}_ppos"] = g[d].agg(lambda v: (v > config.MIDPOINT).mean())
    return pd.DataFrame(out).reset_index().assign(kind="samples")


def _from_dist(raw):
    """Per post and dimension, from p = P(rating = 1..7):
    pred     median of the distribution
    mean     expected rating
    std      standard deviation (low = confident)
    agree    probability of the most likely rating (high = confident)
    entropy  Shannon entropy in bits (low = confident)
    ppos     P(rating above the midpoint)"""
    out = {"post_id": raw["post_id"].to_numpy()}
    for d in config.DIMS:
        p = np.vstack(raw[f"{d}_dist"].to_numpy())
        mean = p @ SCALE
        out[f"{d}_pred"] = (p.cumsum(axis=1) >= 0.5).argmax(axis=1) + 1
        out[f"{d}_mean"] = mean
        out[f"{d}_std"] = np.sqrt(np.clip(p @ SCALE ** 2 - mean ** 2, 0, None))
        out[f"{d}_agree"] = p.max(axis=1)
        out[f"{d}_entropy"] = -(p * np.log2(np.clip(p, 1e-12, 1))).sum(axis=1)
        out[f"{d}_ppos"] = p[:, SCALE > config.MIDPOINT].sum(axis=1)
    return pd.DataFrame(out).assign(kind="dist")


def confidence_signals(pred, d):
    """Scores for deciding which posts the model keeps (higher = more trustworthy).

    The coder's own signals depend on its kind. Calibrated coders also have two signals learned on
    the development posts (calibrate.fit_error_models): dev_label_error, the mean development error of
    the post's label with ties broken by the coder's own signals, and dev_learned."""
    kind = pred["kind"].iloc[0]
    if kind == "dist":
        own = {"max_prob": pred[f"{d}_agree"], "neg_entropy": -pred[f"{d}_entropy"], "neg_spread": -pred[f"{d}_std"]}
    elif kind == "samples":
        own = {"self_consistency": pred[f"{d}_agree"] - 1e-3 * pred[f"{d}_std"], "verbalised": pred[f"{d}_vconf"]}
    else:  # TF-IDF baseline with bootstrap refits
        own = {"neg_bootstrap_spread": -pred[f"{d}_std"]}
    if f"{d}_experr_label" not in pred:
        return own
    tie_breaker = (sum(s.rank(pct=True) for s in own.values()) / len(own)).rank(pct=True)
    return {**own, "dev_label_error": -pred[f"{d}_experr_label"] + 1e-3 * tie_breaker,
            "dev_learned": -pred[f"{d}_experr_learned"]}
