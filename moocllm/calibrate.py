"""Post-hoc calibration on the labelled development posts, and error estimates learned from them.

Open models crowd their ratings into a narrow band of the scale, so the raw labels agree poorly with
human ratings even when the posts are ranked well. A monotone map corrects the scale and keeps the
ranking. It is fitted on the Stanford development run of the same model, prompt and read-out and then
applied unchanged to the test run; test labels are never used. UPenn runs are calibrated on Stanford
too, which keeps UPenn an external test.

  quantile  (the reported label) sends a score through the distribution of the development scores onto
            the distribution of the development gold ratings, so the labels keep the human spread
  isotonic  predicts the mean gold rating; lower error, but rare ratings almost disappear

P(positive) is calibrated with isotonic regression.
"""
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.isotonic import IsotonicRegression
from sklearn.model_selection import KFold

from . import aggregate, config, metrics

# Uncertainty columns used by the learned error model, when the coder has them.
ERROR_FEATURES = ["mean_raw", "agree", "entropy", "std", "vconf", "ppos_raw"]


def dev_twin(run_name):
    """Name of the development run that calibrates a test run."""
    dataset, rest = run_name.split("_", 1)
    if "_test_" not in rest:
        raise ValueError(f"{run_name}: only test runs are calibrated")
    return "stanford_" + rest.replace("_test_", "_dev_")


def quantile_map(x, y):
    """Monotone map from scores x onto the distribution of y. Tied scores share their mid-rank."""
    x, y = np.asarray(x, float), np.sort(np.asarray(y, float))
    v, counts = np.unique(x, return_counts=True)
    mid = (np.cumsum(counts) - counts / 2) / len(x)
    return lambda z: np.quantile(y, np.interp(np.asarray(z, float), v, mid))


def to_label(score):
    """Round half up onto the 1-7 scale."""
    return np.clip(np.floor(np.asarray(score, float) + 0.5), 1, 7)


def _features(df, d, label):
    cols = [f"{d}_{c}" for c in ERROR_FEATURES if f"{d}_{c}" in df]
    return np.column_stack([df[cols].to_numpy(float), np.asarray(label, float)])


def fit_error_models(m, d, folds=5):
    """Two estimates of a calibrated label's absolute error. Each development post gets its label from a
    map fitted on the other folds, so the errors are honest out-of-sample errors.
      by_label  mean error for each label (a lookup table)
      learned   gradient boosting on the coder's uncertainty columns and the label"""
    m = m.assign(**{f"{d}_{c}_raw": m[f"{d}_{c}"] for c in ("mean", "ppos") if f"{d}_{c}" in m})
    oof = np.empty(len(m))
    for tr, va in KFold(folds, shuffle=True, random_state=config.SEED).split(m):
        oof[va] = to_label(quantile_map(m[f"{d}_mean"].iloc[tr], m[d].iloc[tr])(m[f"{d}_mean"].iloc[va]))
    err = np.abs(m[d].to_numpy() - oof)
    learned = HistGradientBoostingRegressor(max_depth=3, max_iter=150, learning_rate=0.05, min_samples_leaf=20, random_state=0)
    return pd.Series(err).groupby(oof).mean(), learned.fit(_features(m, d, oof), err)


def calibrate(dev_pred, test_pred, stanford):
    """Calibrated copy of a coder's test predictions. _mean and _pred move onto the human scale (quantile
    map), _pred_iso is the isotonic label, _ppos becomes calibrated, and _experr_label and _experr_learned
    hold the expected error of _pred. The raw values stay available as _mean_raw, _pred_raw and _ppos_raw."""
    dev = stanford[stanford["split"] == "dev"].merge(dev_pred, on="post_id")
    out = test_pred.copy()
    for d in config.DIMS:
        raw, pos = out[f"{d}_mean"], f"{d}_ppos"
        out[f"{d}_mean_raw"], out[f"{d}_pred_raw"] = raw, out[f"{d}_pred"]
        out[f"{d}_mean"] = quantile_map(dev[f"{d}_mean"], dev[d])(raw)
        out[f"{d}_pred"] = to_label(out[f"{d}_mean"])
        out[f"{d}_pred_iso"] = to_label(IsotonicRegression(out_of_bounds="clip").fit(dev[f"{d}_mean"], dev[d]).predict(raw))
        if pos in out:  # the supervised baselines give no probability
            iso = IsotonicRegression(out_of_bounds="clip", y_min=0, y_max=1).fit(dev[pos], (dev[d] > config.MIDPOINT).astype(float))
            out[f"{pos}_raw"] = out[pos]
            out[pos] = iso.predict(out[f"{pos}_raw"])
        table, learned = fit_error_models(dev, d)
        out[f"{d}_experr_label"] = out[f"{d}_pred"].map(table).fillna(table.max())
        out[f"{d}_experr_learned"] = learned.predict(_features(out, d, out[f"{d}_pred"]))
    return out


def calibrated_run(run_name, stanford):
    """Load a test run and calibrate it with its development run."""
    return calibrate(aggregate.load_predictions(dev_twin(run_name)), aggregate.load_predictions(run_name), stanford)
