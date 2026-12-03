"""How many labelled posts are needed, and does the choice of error estimator matter?

Qwen's few-shot output exists for 3,499 Stanford posts (500 development and 2,999 test posts). Each of 100
repetitions puts them in random order. The first n posts (50 to 1,000) serve as the development set and the
last 2,499 for evaluation, so the evaluation posts are the same for every n and never overlap with the
development posts. UPenn is always evaluated on all its posts. Calibration and error estimation are repeated
from scratch, and nothing is tuned on the evaluation posts.

Error estimators, all fitted to the errors of cross-fitted labels:
  by_label  mean error of each label      ridge     linear model on signals, label and squared label
  forest    random forest                 boosting  the gradient boosting model of the main analysis
  top_prob  the model's own top probability, for reference

For comparison, ridge regression on sentence embeddings is trained and calibrated on the same n posts.

    python -m analysis.label_budget   ->  results/label_budget/{repeats,error_structure}.csv   (about 10 minutes)
"""
import os

os.environ.setdefault("OMP_NUM_THREADS", "1")  # the repetitions run in parallel
import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from scipy.stats import spearmanr
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import RidgeCV
from sklearn.model_selection import KFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from analysis import embed_posts
from moocllm import aggregate, calibrate, config, data, metrics

OUT = config.RESULTS_DIR / "label_budget"
SIZES, REPEATS, N_EVAL = (50, 100, 200, 300, 500, 1000), 100, 2499
FEATURES = ("mean", "agree", "entropy", "std", "ppos")
PENALTIES = np.logspace(-2, 3, 11)


def crossfit_labels(scores, gold, seed, fit=None):
    """Out-of-fold calibrated labels. `fit` trains a scorer on the other folds first (embeddings)."""
    out = np.empty(len(gold))
    for a, b in KFold(5, shuffle=True, random_state=seed).split(scores):
        out[b] = fit(scores[a], gold[a]).predict(scores[b]) if fit else calibrate.to_label(
            calibrate.quantile_map(scores[a], gold[a])(scores[b]))
    return out


def embedding_alpha(X, gold, evaluation, seed):
    def fit(A, b):
        return RidgeCV(alphas=PENALTIES).fit(A, b)
    to_scale, model = calibrate.quantile_map(crossfit_labels(X, gold, seed, fit), gold), fit(X, gold)
    return {k: metrics.kripp_alpha(g, calibrate.to_label(to_scale(model.predict(Z)))) for k, (Z, g) in evaluation.items()}


def features(df, d, label, squared=False):
    cols = [df[[f"{d}_{c}" for c in FEATURES]].to_numpy(float), label]
    return np.column_stack(cols + ([label ** 2] if squared else []))


def evaluate(dev, evaluation, d, seed):
    """Calibrate and fit the error estimators on dev; alpha and gap closed on every evaluation set."""
    x, y = dev[f"{d}_mean"].to_numpy(), dev[d].to_numpy(float)
    to_scale, oof = calibrate.quantile_map(x, y), crossfit_labels(x, y, seed)
    err = np.abs(y - oof)
    table = pd.Series(err).groupby(oof).mean()
    ridge = make_pipeline(StandardScaler(), RidgeCV(alphas=PENALTIES)).fit(features(dev, d, oof, True), err)
    forest = RandomForestRegressor(300, min_samples_leaf=10, random_state=0, n_jobs=1).fit(features(dev, d, oof), err)
    boosting = HistGradientBoostingRegressor(max_depth=3, max_iter=150, learning_rate=0.05, min_samples_leaf=20,
                                             random_state=0).fit(features(dev, d, oof), err)
    rows = []
    for name, ev in evaluation.items():
        gold, label = ev[d].to_numpy(float), calibrate.to_label(to_scale(ev[f"{d}_mean"]))
        own = sum(s.rank(pct=True) for s in (ev[f"{d}_agree"], -ev[f"{d}_entropy"], -ev[f"{d}_std"])) / 3
        conf = {"top_prob": ev[f"{d}_agree"],
                "by_label": -pd.Series(label).map(table).fillna(table.max()) + 1e-3 * own,  # ties: the model's own signals
                "ridge": -ridge.predict(features(ev, d, label, True)),
                "forest": -forest.predict(features(ev, d, label)), "boosting": -boosting.predict(features(ev, d, label))}
        rows.append({"dataset": name, "dim": d, "alpha": metrics.kripp_alpha(gold, label),
                     **{f"gap_{k}": metrics.gap_closed(gold, label, c) for k, c in conf.items()}})
    return rows


def repetition(r, st, up, X_st, X_up):
    order = np.random.default_rng(1000 + r).permutation(len(st))
    last, rows = order[-N_EVAL:], []
    for n in SIZES:
        dev = st.iloc[order[:n]].reset_index(drop=True)
        for d in config.DIMS:
            evaluation = {"stanford": (X_st[last], st.iloc[last].reset_index(drop=True))} | ({"upenn": (X_up, up)} if d == "urgency" else {})
            emb = embedding_alpha(X_st[order[:n]], dev[d].to_numpy(float),
                                  {k: (X, ev[d].to_numpy(float)) for k, (X, ev) in evaluation.items()}, r)
            rows += [{"repeat": r, "n": n, **x, "alpha_emb": emb[x["dataset"]]}
                     for x in evaluate(dev, {k: ev for k, (_, ev) in evaluation.items()}, d, r)]
    return rows


def error_structure(stanford):
    """Why confidence works differently per dimension (main analysis, Stanford test posts)."""
    rows, test = [], stanford[stanford["split"] == "test"]
    for model in config.MODELS:
        m = test.merge(calibrate.calibrated_run(f"stanford_{model}_fewshot_test_dist", stanford), on="post_id")
        for d in config.DIMS:
            err, label, top = np.abs(m[d] - m[f"{d}_pred"]), m[f"{d}_pred"], m[f"{d}_agree"]
            explained = ((err.groupby(label).transform("mean") - err.mean()) ** 2).sum() / ((err - err.mean()) ** 2).sum()
            within = [(len(g), spearmanr(top[g.index], g).statistic) for _, g in err.groupby(label) if len(g) >= 50 and g.std() > 0]
            rows.append({"model": model, "dim": d, "error_variance_explained_by_label": explained,
                         "spearman_topprob_error_within_label": np.average([w[1] for w in within], weights=[w[0] for w in within]),
                         "share_of_most_common_gold_rating": m[d].value_counts(normalize=True).iloc[0]})
    return pd.DataFrame(rows)


def main():
    stanford, up = data.load_split("stanford"), data.load_split("upenn")
    runs = pd.concat([aggregate.load_predictions(f"stanford_qwen9b_fewshot_{s}_dist") for s in ("dev", "test")])
    st = stanford[stanford["split"] != "train"].merge(runs, on="post_id")
    up = up.merge(aggregate.load_predictions("upenn_qwen9b_fewshot_test_dist"), on="post_id")
    X_st, X_up = embed_posts.load("stanford", st["post_id"]), embed_posts.load("upenn", up["post_id"])
    rows = Parallel(n_jobs=-2)(delayed(repetition)(r, st, up, X_st, X_up) for r in range(REPEATS))
    OUT.mkdir(parents=True, exist_ok=True)
    pd.DataFrame([x for r in rows for x in r]).round(5).to_csv(OUT / "repeats.csv", index=False)
    error_structure(stanford).round(4).to_csv(OUT / "error_structure.csv", index=False)
    print("Wrote", OUT)


if __name__ == "__main__":
    main()
