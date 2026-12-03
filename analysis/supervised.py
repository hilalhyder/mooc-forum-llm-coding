"""Supervised baselines, evaluated like the LLMs and compared with Qwen (few-shot, distribution read-out).

  tfidf    TF-IDF + ridge regression
  emb      sentence embeddings (analysis/embed_posts.py) + ridge regression; penalty chosen by
           cross-validation inside the training posts
  roberta  fine-tuned RoBERTa-base (kaggle/finetune_roberta.py); seed 13 is reported, the other seeds
           (roberta_s14, roberta_s15) show the variation between training runs

Each is trained on the full Stanford pool, on the pool without the test post's domain (*_lodo) and, for
tfidf and emb, on the 500 development posts only (*_500). All are calibrated on the development posts.

    python -m analysis.supervised   ->  results/supervised/*.csv
"""
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.linear_model import RidgeCV
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import KFold

from analysis import embed_posts
from moocllm import baseline, calibrate, config, data, metrics, triage

OUT = config.RESULTS_DIR / "supervised"
ROBERTA = config.RUNS_DIR / "finetune"
DIMS, SEEDS, BOOT = config.DIMS, (13, 14, 15), 2000
LABELS = {"quantile": "pred", "isotonic": "pred_iso", "raw": "pred_raw"}


def frame(ids, scores):
    out = pd.DataFrame({"post_id": np.asarray(ids)})
    for k, d in enumerate(DIMS):
        out[f"{d}_mean"] = np.clip(scores[:, k], 1, 7)
        out[f"{d}_pred"] = np.clip(np.round(scores[:, k]), 1, 7)
    return out


def ridge(X, Y, *new):
    """Fit on X, Y and predict every matrix in `new`; one model per dimension."""
    models = [RidgeCV(alphas=np.logspace(-2, 3, 11), cv=5).fit(X, Y[:, k]) for k in range(len(DIMS))]
    return [np.column_stack([m.predict(Z) for m in models]) for Z in new]


def tfidf_coders(train, dev, test, up):
    yield "tfidf", baseline.predict(train, dev), {"stanford": baseline.predict(train, test), "upenn": baseline.predict(train, up)}
    yield "tfidf_lodo", baseline.predict(train, dev, lodo=True), {"stanford": baseline.predict(train, test, lodo=True)}
    # trained on the development posts: their own scores are out-of-fold
    folds = KFold(5, shuffle=True, random_state=config.SEED).split(dev)
    oof = pd.concat([baseline.predict(dev.iloc[a], dev.iloc[b]) for a, b in folds])
    yield "tfidf_500", oof, {"stanford": baseline.predict(dev, test), "upenn": baseline.predict(dev, up)}


def embedding_coders(train, dev, test, up):
    X, Xd, Xt = (embed_posts.load("stanford", s["post_id"]) for s in (train, dev, test))
    Xu = embed_posts.load("upenn", up["post_id"])
    Y, Yd = train[DIMS].to_numpy(float), dev[DIMS].to_numpy(float)
    d, t, u = ridge(X, Y, Xd, Xt, Xu)
    yield "emb", frame(dev["post_id"], d), {"stanford": frame(test["post_id"], t), "upenn": frame(up["post_id"], u)}

    d, t = np.empty((len(dev), 3)), np.empty((len(test), 3))
    for dom in train["domain"].unique():
        fit, i, j = ((s["domain"] == dom).to_numpy() for s in (train, dev, test))
        d[i], t[j] = ridge(X[~fit], Y[~fit], Xd[i], Xt[j])
    yield "emb_lodo", frame(dev["post_id"], d), {"stanford": frame(test["post_id"], t)}

    oof = np.empty((len(dev), 3))
    for a, b in KFold(5, shuffle=True, random_state=config.SEED).split(Xd):
        oof[b] = ridge(Xd[a], Yd[a], Xd[b])[0]
    t, u = ridge(Xd, Yd, Xt, Xu)
    yield "emb_500", frame(dev["post_id"], oof), {"stanford": frame(test["post_id"], t), "upenn": frame(up["post_id"], u)}


def roberta_coders(train, dev, test, up):
    def part(df, dataset, posts):
        g = df[df["dataset"] == dataset].set_index("post_id")
        return frame(posts["post_id"], g.loc[posts["post_id"], [f"{d}_score" for d in DIMS]].to_numpy(float))

    for s in SEEDS:
        tag = "" if s == SEEDS[0] else f"_s{s}"
        full = pd.read_csv(ROBERTA / f"all_s{s}.csv", dtype={"post_id": str})
        yield "roberta" + tag, part(full, "stanford", dev), {"stanford": part(full, "stanford", test), "upenn": part(full, "upenn", up)}
        lodo = pd.concat([pd.read_csv(ROBERTA / f"no_{g}_s{s}.csv", dtype={"post_id": str}) for g in train["domain"].unique()])
        yield "roberta_lodo" + tag, part(lodo, "stanford", dev), {"stanford": part(lodo, "stanford", test)}


def supervised_coders(stanford, up):
    """(dataset, coder) -> test posts with calibrated predictions"""
    train, dev, test = (stanford[stanford["split"] == s].reset_index(drop=True) for s in ("train", "dev", "test"))
    posts, coders = {"stanford": test, "upenn": up}, {}
    for family in (tfidf_coders, embedding_coders, roberta_coders):
        for name, p_dev, p_test in family(train, dev, test, up):
            for ds, p in p_test.items():
                coders[ds, name] = posts[ds].merge(calibrate.calibrate(p_dev, p, stanford), on="post_id")
            print("calibrated", name, flush=True)
    return coders


def llm_coder(run, stanford, posts):
    return posts.merge(calibrate.calibrated_run(run, stanford), on="post_id")


def compare_alpha(llm, other):
    """One row per dimension: alpha of the LLM minus alpha of the other coder, on the posts both have coded."""
    rows = []
    for d in (d for d in DIMS if llm[d].notna().any()):
        j = llm[["post_id", d, f"{d}_pred"]].merge(other[["post_id", f"{d}_pred"]], on="post_id", suffixes=("_llm", "_other"))
        rows.append({"dim": d, **metrics.paired_alpha_diff(j[d], j[f"{d}_pred_llm"], j[f"{d}_pred_other"], BOOT)})
    return rows


def compare_triage(posts, llm, others):
    """Share of urgent posts seen, and the LLM's share minus the other coder's, with a paired bootstrap over queues."""
    q, rng, rows = triage.make_queues(posts), np.random.default_rng(0), []
    for b in triage.BUDGETS:
        h = {c: triage.hits(q, triage.urgency_score(q, m), b) for c, m in {"llm": llm, **others}.items()}
        a, urgent = h["llm"]["read"].to_numpy(), h["llm"]["urgent"].to_numpy()
        idx = rng.integers(0, len(urgent), (BOOT, len(urgent)))
        for c in others:
            o = h[c]["read"].to_numpy()
            lo, hi = np.percentile((a[idx].sum(1) - o[idx].sum(1)) / urgent[idx].sum(1), [2.5, 97.5])
            rows.append({"budget": b, "coder": c, "recall": o.sum() / urgent.sum(), "llm_recall": a.sum() / urgent.sum(),
                         "diff": (a.sum() - o.sum()) / urgent.sum(), "lo": lo, "hi": hi})
    return rows


def main():
    stanford, up = data.load_split("stanford"), data.load_split("upenn")
    posts = {"stanford": stanford[stanford["split"] == "test"], "upenn": up}
    coders = {(ds, m): llm_coder(f"{ds}_{m}_fewshot_test_dist", stanford, posts[ds]) for ds in posts for m in config.MODELS}
    coders |= supervised_coders(stanford, up)
    rows = {k: [] for k in ("agreement", "agreement_by_domain", "ranking", "alpha_diff", "triage")}
    for (ds, c), m in coders.items():
        key = {"dataset": ds, "coder": c}
        for d in (d for d in DIMS if m[d].notna().any()):
            rows["agreement"] += [{**key, "dim": d, "label": k, **metrics.agreement(m[d], m[f"{d}_{v}"])} for k, v in LABELS.items()]
            rows["agreement_by_domain"] += [{**key, "dim": d, "domain": dom, **metrics.agreement(g[d], g[f"{d}_pred"])}
                                            for dom, g in m.groupby("domain")]
        rows["ranking"].append({**key, "auc": roc_auc_score(m["urgency"] > config.MIDPOINT, m["urgency_mean_raw"]),
                                "spearman": spearmanr(m["urgency"], m["urgency_mean_raw"]).statistic})
        if c != "qwen9b":
            rows["alpha_diff"] += [{**key, **r} for r in compare_alpha(coders[ds, "qwen9b"], m)]
    for ds in posts:
        others = {c: m for (d2, c), m in coders.items() if d2 == ds and c != "qwen9b"}
        rows["triage"] += [{"dataset": ds, **r} for r in compare_triage(posts[ds], coders[ds, "qwen9b"], others)]
    OUT.mkdir(parents=True, exist_ok=True)
    for name, r in rows.items():
        pd.DataFrame(r).round(4).to_csv(OUT / f"{name}.csv", index=False)
    print("Wrote", OUT)


if __name__ == "__main__":
    main()
