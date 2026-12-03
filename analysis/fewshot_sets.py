"""How much do Qwen's results depend on the eight few-shot examples?

Compares the example set of the main analysis (seed 13) with two further sets (seeds 14 and 15, runs from
kaggle/fewshot_sets.py), each calibrated on its own development run, and repeats the comparisons with the
supervised models for every set. Control: the first set was run again on the development posts.

    python -m analysis.fewshot_sets   ->  results/fewshot_sets/*.csv
"""
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score

from analysis import handoff, supervised
from moocllm import aggregate, config, data, metrics, triage

OUT = config.RESULTS_DIR / "fewshot_sets"
SETS = {1: "fewshot", 2: "fs14", 3: "fs15"}  # set -> name in the run folders


def control():
    a, b = (aggregate.load_predictions(f"stanford_qwen9b_{k}_dev_dist") for k in ("fewshot", "fs13"))
    m = a.merge(b, on="post_id", suffixes=("_a", "_b"))
    return [{"dim": d, "n": len(m), "max_abs_diff_expected_rating": (m[f"{d}_mean_a"] - m[f"{d}_mean_b"]).abs().max(),
             "spearman": spearmanr(m[f"{d}_mean_a"], m[f"{d}_mean_b"]).statistic} for d in config.DIMS]


def main():
    stanford, up = data.load_split("stanford"), data.load_split("upenn")
    dev = stanford[stanford["split"] == "dev"]
    posts = {"stanford": stanford[stanford["split"] == "test"], "upenn": up}
    others = supervised.supervised_coders(stanford, up)
    rows = {k: [] for k in ("results", "ranking", "handoff", "alpha_diff", "triage")}
    rows["control"] = control()
    for number, key in SETS.items():
        d_pred = dev.merge(aggregate.load_predictions(f"stanford_qwen9b_{key}_dev_dist"), on="post_id")
        rows["ranking"].append({"set": number, "posts": "stanford dev", "auc": roc_auc_score(d_pred["urgency"] > config.MIDPOINT, d_pred["urgency_mean"])})
        for ds, p in posts.items():
            m = supervised.llm_coder(f"{ds}_qwen9b_{key}_test_dist", stanford, p)
            rows["ranking"].append({"set": number, "posts": f"{ds} test", "auc": roc_auc_score(m["urgency"] > config.MIDPOINT, m["urgency_mean_raw"])})
            for d in (d for d in config.DIMS if m[d].notna().any()):
                head = {"set": number, "dataset": ds, "dim": d}
                signals = aggregate.confidence_signals(m, d)
                rows["results"].append({**head, "n": len(m), "alpha": metrics.kripp_alpha(m[d], m[f"{d}_pred"]),
                                        **{f"gap_{s}": metrics.gap_closed(m[d], m[f"{d}_pred"], signals[s]) for s in handoff.SIGNALS}})
                rows["handoff"] += [{**head, **r} for r in handoff.all_signals(m, d, dev[d].median())]
            compared = {c: o for (d2, c), o in others.items() if d2 == ds}
            for c, o in compared.items():
                rows["alpha_diff"] += [{"set": number, "dataset": ds, "coder": c, **r} for r in supervised.compare_alpha(m, o)]
            rows["triage"] += [{"set": number, "dataset": ds, **r} for r in supervised.compare_triage(p, m, compared)]
    OUT.mkdir(parents=True, exist_ok=True)
    for name, r in rows.items():
        pd.DataFrame(r).round(4).to_csv(OUT / f"{name}.csv", index=False)
    print("Wrote", OUT)


if __name__ == "__main__":
    main()
