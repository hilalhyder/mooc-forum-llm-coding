"""Simulated instructor triage.

The test posts of each course arrive in chronological queues of 50. The instructor reads the 5, 10 or
20 posts of each queue with the highest predicted urgency. We count how many urgent posts are among them.
"""
import numpy as np
import pandas as pd

from . import config

QUEUE = 50
BUDGETS = (5, 10, 20)


def make_queues(test):
    t = pd.to_datetime(test["created_at"], errors="coerce")
    df = test.assign(_t=t).sort_values(["course", "_t"])
    queue_id = df["course"].astype(str) + "#" + (df.groupby("course").cumcount() // QUEUE).astype(str)
    return df.assign(queue_id=queue_id).drop(columns="_t")


def hits(queues, score, budget):
    """Per queue: urgent posts among those read (read) and urgent posts in total (urgent).
    score: one value per row of `queues`, higher = read first; ties are read in order of arrival."""
    df = queues.assign(_s=np.asarray(score, float), urgent=queues["urgency"] > config.MIDPOINT)
    rank = df.groupby("queue_id")["_s"].rank(ascending=False, method="first")
    return df.assign(read=(rank <= budget) & df["urgent"]).groupby("queue_id")[["read", "urgent"]].sum()


def recall(queues, score, budget):
    """Share of the urgent posts that is read; ties are broken at random (sampled answers have many)."""
    noise = np.random.default_rng(0).random(len(queues)) * 1e-9
    h = hits(queues, np.asarray(score, float) + noise, budget)
    return h["read"].sum() / h["urgent"].sum()


def urgency_score(queues, pred):
    """A coder's urgency score for every post of the queues. Calibration is monotone, so the raw score is
    used: the calibrated one has ties. A post without a prediction gets the midpoint."""
    return pred.set_index("post_id")["urgency_mean_raw"].reindex(queues["post_id"]).fillna(config.MIDPOINT).to_numpy()
