"""Evaluate calibrated test runs and the TF-IDF baseline: results/<dataset>/*.csv

  agreement            agreement with the gold ratings; label = quantile, isotonic or raw
  agreement_by_domain  quantile label, per course domain
  selective            area under the risk-coverage curve and gap closed, per confidence signal
  risk_coverage        the curves themselves
  probability          calibration of P(positive), and how far the raw ratings crowd around the midpoint
  triage               share of urgent posts an instructor would see
"""
import numpy as np
import pandas as pd

from . import aggregate, baseline, calibrate, config, metrics, triage

LABELS = {"quantile": "pred", "isotonic": "pred_iso", "raw": "pred_raw"}


def tfidf_coders(test, stanford):
    """The TF-IDF baseline trained on Stanford, treated like the LLMs: calibrated on its own development
    predictions and with its own uncertainty signal. On Stanford also trained without the test domain."""
    train, dev = (stanford[stanford["split"] == s] for s in ("train", "dev"))
    same_corpus = test["domain"].isin(train["domain"]).all()
    for name, lodo in {"tfidf": False, **({"tfidf_lodo": True} if same_corpus else {})}.items():
        p_dev, p_test = (baseline.predict(train, x, lodo=lodo, n_boot=config.BASELINE_BOOT) for x in (dev, test))
        yield name, calibrate.calibrate(p_dev, p_test, stanford)


def build(df, runs, out_dir, stanford):
    """df: the split file of the evaluated dataset; stanford: the Stanford split file."""
    test = df[df["split"] == "test"]
    coders = {r: calibrate.calibrated_run(r, stanford) for r in runs} | dict(tfidf_coders(test, stanford))
    rows = {k: [] for k in ("agreement", "agreement_by_domain", "selective", "risk_coverage", "probability", "triage")}
    queues = triage.make_queues(test)
    for name, pred in coders.items():
        m = test.merge(pred, on="post_id")
        for d in config.DIMS:
            if m[d].isna().all():
                continue  # UPenn has urgency ratings only
            gold, label = m[d], m[f"{d}_pred"]
            key = {"coder": name, "dim": d}
            rows["agreement"] += [{**key, "label": k, **metrics.agreement(gold, m[f"{d}_{c}"])} for k, c in LABELS.items()]
            rows["agreement_by_domain"] += [{**key, "domain": dom, **metrics.agreement(g[d], g[f"{d}_pred"])}
                                            for dom, g in m.groupby("domain")]
            signals = aggregate.confidence_signals(m, d) | {"oracle": -np.abs(gold - label)}
            for s, conf in signals.items():
                rows["selective"].append({**key, "signal": s, "aurc": metrics.aurc(gold, label, conf),
                                          "gap_closed": metrics.gap_closed(gold, label, conf)})
                rows["risk_coverage"] += metrics.risk_coverage(gold, label, conf).assign(**key, signal=s).to_dict("records")
            rows["selective"].append({**key, "signal": "random", "aurc": np.abs(gold - label).mean(), "gap_closed": 0.0})
            if f"{d}_ppos" in m:
                rows["probability"].append({**key, "ece": metrics.ece(gold > config.MIDPOINT, m[f"{d}_ppos"]),
                                            "positive_rate": (gold > config.MIDPOINT).mean(),
                                            "raw_ratings_3_or_4": m[f"{d}_pred_raw"].isin([3, 4]).mean()})
        score = triage.urgency_score(queues, pred)
        rows["triage"] += [{"coder": name, "budget": b, "recall": triage.recall(queues, score, b)} for b in triage.BUDGETS]
    for b in triage.BUDGETS:
        rows["triage"].append({"coder": "oracle", "budget": b, "recall": triage.recall(queues, queues["urgency"], b)})
    out_dir.mkdir(parents=True, exist_ok=True)
    for name, r in rows.items():
        pd.DataFrame(r).round(4).to_csv(out_dir / f"{name}.csv", index=False)
    print(f"Wrote {', '.join(rows)} to {out_dir}")
