"""What a hand-off of half of the posts does: which posts the model keeps, which go to a human, and how good
the combined coding is.

A low error on the kept posts is not enough: a signal can reach it by keeping posts with the most common
rating. For every signal we therefore report
  kept_mae, kept_alpha   quality of the model's labels on the posts it keeps
  kept_top_labels        share of the kept posts that carry the two most common labels
  pos_to_human           share of the positive posts (gold rating above 4) that go to the human
  combined_alpha         all posts, with the gold rating standing in for the human's code (upper bound)
Reference signals: a random order, and a trivial rule that keeps the labels closest to the median
development rating. Their ties are broken at random and the results averaged over 200 repetitions.

    python -m analysis.handoff   ->  results/handoff/handoff.csv
"""
import numpy as np
import pandas as pd

from moocllm import aggregate, calibrate, config, data, metrics

OUT = config.RESULTS_DIR / "handoff"
COVERAGE, REPS = 0.5, 200
SIGNALS = ("max_prob", "dev_label_error", "dev_learned")


def handoff(gold, pred, conf):
    gold, pred = np.asarray(gold, float), np.asarray(pred, float)
    keep = np.zeros(len(gold), bool)
    keep[np.argsort(-np.asarray(conf, float), kind="stable")[:int(round(COVERAGE * len(gold)))]] = True
    positive = gold > config.MIDPOINT
    return {"kept_mae": np.abs(gold - pred)[keep].mean(),
            "kept_alpha": metrics.kripp_alpha(gold[keep], pred[keep]),
            "kept_top_labels": pd.Series(pred[keep]).value_counts(normalize=True).iloc[:2].sum(),
            "pos_to_human": (positive & ~keep).sum() / positive.sum(),
            "combined_alpha": metrics.kripp_alpha(gold, np.where(keep, pred, gold))}


def all_signals(m, d, dev_median):
    """One row per signal for the calibrated predictions m."""
    gold, pred, rng = m[d], m[f"{d}_pred"], np.random.default_rng(0)
    closeness = -np.abs(pred.to_numpy(float) - dev_median)
    orders = {"random": [rng.random(len(m)) for _ in range(REPS)],
              "trivial": [closeness + 1e-6 * rng.random(len(m)) for _ in range(REPS)]}
    own = aggregate.confidence_signals(m, d)
    orders |= {s: [own[s]] for s in SIGNALS}
    return [{"signal": s, **pd.DataFrame([handoff(gold, pred, c) for c in o]).mean()} for s, o in orders.items()]


def main():
    stanford = data.load_split("stanford")
    dev, rows = stanford[stanford["split"] == "dev"], []
    for ds in ("stanford", "upenn"):
        df = data.load_split(ds)
        for model in config.MODELS:
            m = df[df["split"] == "test"].merge(calibrate.calibrated_run(f"{ds}_{model}_fewshot_test_dist", stanford), on="post_id")
            for d in (d for d in config.DIMS if m[d].notna().any()):
                rows += [{"dataset": ds, "model": model, "dim": d, **r} for r in all_signals(m, d, dev[d].median())]
                rows.append({"dataset": ds, "model": model, "dim": d, "signal": "all posts (no hand-off)",
                             "kept_mae": np.abs(m[d] - m[f"{d}_pred"]).mean(), "kept_alpha": metrics.kripp_alpha(m[d], m[f"{d}_pred"])})
    OUT.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).round(4).to_csv(OUT / "handoff.csv", index=False)
    print("Wrote", OUT)


if __name__ == "__main__":
    main()
