"""Offline checks on made-up data: no posts, no GPU and no network needed."""
import json
import sys
import types
from types import SimpleNamespace as NS

import numpy as np
import pandas as pd
import pytest

from moocllm import aggregate, calibrate, config, data, metrics, prompts, report, triage, vllm_runner


def make_posts(n=1500, seed=0):
    """Invented posts in the format of the Stanford release."""
    rng = np.random.default_rng(seed)
    texts = ["I am stuck on question 3, the deadline is tonight", "Great lecture, thanks!", "Where can I find the slides?",
             "The quiz says my answer is wrong", "Here is how I solved it: first compute the mean"]
    urgency = rng.integers(1, 8, n).astype(float)
    return pd.DataFrame({
        "Text": [f"{texts[i % 5]} (post {i}, level {int(u)})" for i, u in enumerate(urgency)], "Urgency(1-7)": urgency,
        "Confusion(1-7)": np.clip(urgency + rng.normal(0, 1, n), 1, 7).round(1), "Sentiment(1-7)": np.clip(rng.normal(4.2, 1, n), 1, 7).round(1),
        "CourseType": [("Education", "Humanities", "Medicine")[i % 3] for i in range(n)], "forum_post_id": [f"p{i}" for i in range(n)],
        "course_display_name": [f"Course{i % 5}" for i in range(n)], "created_at": pd.date_range("2014-01-01", periods=n, freq="h").astype(str)})


@pytest.fixture
def posts(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "RUNS_DIR", tmp_path / "runs")
    monkeypatch.setattr(prompts, "CODEBOOK_FILE", tmp_path / "codebook.txt")
    (tmp_path / "codebook.txt").write_text("URGENCY: 1 = low, 7 = high", encoding="utf-8")
    make_posts().to_csv(tmp_path / "posts.csv", index=False)
    return data.split(data.load_stanford(tmp_path / "posts.csv"), dev_size=400, test_size=600)


def squeezed(gold, rng):
    """A model that is weakly informative and crowds its ratings around 4, with more noise above the midpoint."""
    return 4 + 0.15 * (gold - 4) + rng.normal(0, 0.25 if gold <= 4 else 0.8)


def write_run(name, df, seed=1):
    rng, folder = np.random.default_rng(seed), config.RUNS_DIR / name
    folder.mkdir(parents=True)
    with open(folder / "raw.jsonl", "w") as f:
        for _, r in df.iterrows():
            out = {}
            for d in config.DIMS:
                p = np.exp(-(np.arange(1, 8) - squeezed(r[d], rng)) ** 2)
                out[f"{d}_dist"] = (p / p.sum()).tolist()
            f.write(json.dumps({"post_id": r["post_id"], "sample": 0, "ok": True, "output": out}) + "\n")


def test_split_is_reproducible_and_stratified(posts):
    again = data.split(posts.drop(columns="split"), dev_size=400, test_size=600)
    assert (again["split"] == posts["split"]).all()
    assert posts["split"].value_counts().to_dict() == {"test": 600, "train": 500, "dev": 400}
    shares = posts.groupby("split")["urgency"].apply(lambda u: (u > 4.5).mean())
    assert shares.max() - shares.min() < 0.02


def test_upenn_loader_recovers_courses(tmp_path):
    (tmp_path / "data-per-course").mkdir()
    parts = []
    for k, course in enumerate(("acc", "calc")):  # ids repeat across courses; (id, post_time) is unique
        part = pd.DataFrame({"id": range(40), "post_time": 1379316785 + k * 10_000_000 + np.arange(40),
                             "post_text": [f"question {i}" for i in range(40)], "Urgency_1_7": 4})
        part.to_csv(tmp_path / "data-per-course" / f"{course}1_CODED.csv", index=False)
        parts.append(part)
    pd.concat(parts).to_csv(tmp_path / "All.csv", index=False)
    df = data.load_upenn(tmp_path / "All.csv")
    assert len(df) == 80 and df["post_id"].is_unique and set(df["course"]) == {"acc", "calc"}
    assert df["confusion"].isna().all() and (df["split"] == "test").all()


def test_prompt(posts):
    examples = data.fewshot_examples(posts)
    assert len(examples) == 8 and (examples["split"] == "train").all()
    with pytest.warns(UserWarning, match="differs"):  # the codebook of this test is not the one of the paper
        few, zero = prompts.system_prompt("fewshot", examples), prompts.system_prompt("zeroshot")
    assert "URGENCY: 1 = low" in zero and "<post>" not in zero and few.count("<post>") == 8


class FakeLLM:
    """Answers like vLLM: always rating 5 (distribution read-out) or five JSON answers (samples)."""
    calls = 0

    def __init__(self, **kw):
        pass

    def get_tokenizer(self):
        return NS(encode=lambda s, add_special_tokens: [int(s)])

    def chat(self, convs, params, **kw):
        FakeLLM.calls += len(convs)
        step = {k: NS(logprob=np.log(0.7 if k == 5 else 0.05)) for k in range(1, 8)}
        text = json.dumps({k: 5 for d in config.DIMS for k in (d, f"{d}_confidence")})
        return [NS(outputs=[NS(logprobs=[step], text=text)] * getattr(params, "n", 1)) for _ in convs]


@pytest.mark.filterwarnings("ignore:codebook.txt differs")
def test_runner_codes_and_resumes(posts, monkeypatch):
    fake = types.ModuleType("vllm")
    fake.LLM, fake.SamplingParams = FakeLLM, NS
    fake.sampling_params = types.ModuleType("vllm.sampling_params")
    fake.sampling_params.StructuredOutputsParams = NS
    monkeypatch.setitem(sys.modules, "vllm", fake)
    monkeypatch.setitem(sys.modules, "vllm.sampling_params", fake.sampling_params)
    some = posts.head(10)
    vllm_runner.run("d", "qwen9b", "zeroshot", some.head(6), chunk=4)
    FakeLLM.calls = 0
    vllm_runner.run("d", "qwen9b", "zeroshot", some, chunk=4)
    assert FakeLLM.calls == 4 * 3  # only the four new posts, three dimensions each
    pred = aggregate.load_predictions("d")
    assert len(pred) == 10 and (pred["urgency_pred"] == 5).all() and np.allclose(pred["urgency_agree"], 0.7)
    vllm_runner.run("s", "qwen9b", "fewshot", some, method="samples", examples=data.fewshot_examples(posts))
    pred = aggregate.load_predictions("s")
    assert len(pred) == 10 and (pred["urgency_agree"] == 1).all() and np.allclose(pred["urgency_vconf"], 0.05)


def test_calibration_and_learned_signals(posts):
    write_run("stanford_m_fewshot_dev_dist", posts[posts["split"] == "dev"], seed=1)
    write_run("stanford_m_fewshot_test_dist", posts[posts["split"] == "test"], seed=2)
    assert calibrate.dev_twin("upenn_m_fewshot_test_dist") == "stanford_m_fewshot_dev_dist"
    m = posts.merge(calibrate.calibrated_run("stanford_m_fewshot_test_dist", posts), on="post_id")
    gold, label = m["urgency"], m["urgency_pred"]
    assert metrics.kripp_alpha(gold, label) > metrics.kripp_alpha(gold, m["urgency_pred_raw"]) + 0.2
    assert abs(label.std() - gold.std()) < 0.25 * gold.std()  # the human spread is kept ...
    assert m["urgency_pred_iso"].std() < label.std()          # ... which isotonic regression does not do
    signals = aggregate.confidence_signals(m, "urgency")
    for s in ("dev_label_error", "dev_learned"):
        assert metrics.gap_closed(gold, label, signals[s]) > max(0.1, metrics.gap_closed(gold, label, signals["max_prob"]))


def test_report(posts, tmp_path, monkeypatch):
    monkeypatch.setattr(config, "BASELINE_BOOT", 2)
    write_run("stanford_m_fewshot_dev_dist", posts[posts["split"] == "dev"], seed=1)
    write_run("stanford_m_fewshot_test_dist", posts[posts["split"] == "test"], seed=2)
    report.build(posts, ["stanford_m_fewshot_test_dist"], tmp_path / "res", posts)
    agreement = pd.read_csv(tmp_path / "res" / "agreement.csv")
    assert set(agreement["coder"]) == {"stanford_m_fewshot_test_dist", "tfidf", "tfidf_lodo"}
    selective = pd.read_csv(tmp_path / "res" / "selective.csv").set_index(["coder", "dim", "signal"])["gap_closed"]
    assert selective["tfidf", "urgency", "oracle"] == 1 and selective["tfidf", "urgency", "random"] == 0


def test_quantile_map():
    rng = np.random.default_rng(0)
    x, y = rng.normal(4, 0.2, 400), rng.choice([1, 2, 2, 3, 5, 6], 400).astype(float)
    f = calibrate.quantile_map(x, y)
    assert (np.diff(f(np.sort(x))) >= 0).all() and abs(f(x).std() - y.std()) < 0.1 * y.std()
    assert f([x.min() - 1])[0] == y.min() and f([x.max() + 1])[0] == y.max()
    assert calibrate.quantile_map([1, 2, 2, 2, 3], [1, 2, 3, 4, 5])([2])[0] == 3  # ties share one value


def test_metrics():
    g = np.arange(1.0, 8.0)
    assert metrics.kripp_alpha(g, g) == 1
    assert abs(metrics.kripp_alpha([1, 2, 3, 4], [1, 2, 3, 5]) - (1 - 0.25 / (2 * 13.875 / 7))) < 1e-12  # by hand
    assert metrics.ece([0, 1], [0.0, 1.0]) == 0
    assert list(calibrate.to_label([3.5, 2.4, 9])) == [4, 2, 7]


def test_triage():
    q = triage.make_queues(pd.DataFrame({"post_id": range(100), "course": "a", "created_at": pd.date_range("2020", periods=100),
                                         "urgency": [7] * 10 + [1] * 40 + [7] * 5 + [1] * 45}))
    assert q["queue_id"].nunique() == 2
    assert triage.recall(q, q["urgency"], 5) == 10 / 15  # five of ten, and five of five
