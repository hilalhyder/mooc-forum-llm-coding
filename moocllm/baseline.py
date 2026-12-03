"""TF-IDF baseline: word unigrams and bigrams with ridge regression, one model per dimension."""
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline

from . import config


def _model():
    return make_pipeline(TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True), Ridge(alpha=1.0))


def predict(train, test, lodo=False, n_boot=0, seed=config.SEED):
    """Fit on `train`, predict `test`. With lodo=True each domain is predicted by a model trained on the
    other domains. n_boot > 0 adds the spread of that many bootstrap refits (_std) as uncertainty signal."""
    out = pd.DataFrame({"post_id": test["post_id"].to_numpy()})
    rng = np.random.default_rng(seed)
    groups = list(test.groupby("domain").indices.items()) if lodo else [(None, np.arange(len(test)))]
    for d in config.DIMS:
        scores, spread = np.empty(len(test)), np.empty(len(test))
        for dom, idx in groups:
            tr = train[train["domain"] != dom] if lodo else train
            texts = test["text"].iloc[idx]
            scores[idx] = _model().fit(tr["text"], tr[d]).predict(texts)
            if n_boot:
                samples = (tr.iloc[rng.integers(0, len(tr), len(tr))] for _ in range(n_boot))
                spread[idx] = np.std([_model().fit(b["text"], b[d]).predict(texts) for b in samples], axis=0)
        out[f"{d}_mean"] = np.clip(scores, 1, 7)
        out[f"{d}_pred"] = np.clip(np.round(scores), 1, 7)
        if n_boot:
            out[f"{d}_std"] = spread
    return out.assign(kind="baseline")
