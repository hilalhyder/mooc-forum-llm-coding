"""Load the two corpora, split them reproducibly and draw few-shot examples."""
import re
from pathlib import Path

import numpy as np
import pandas as pd

from . import config

STANFORD_COLUMNS = {"Text": "text", "forum_post_id": "post_id", "CourseType": "domain", "course_display_name": "course",
                    "created_at": "created_at", "Urgency(1-7)": "urgency", "Confusion(1-7)": "confusion",
                    "Sentiment(1-7)": "sentiment"}


def split_file(dataset):
    return config.DATA_DIR / f"{dataset}_split.csv"


def load_split(dataset):
    path = split_file(dataset)
    if not path.exists():
        raise SystemExit(f"Run `python -m moocllm prepare --dataset {dataset} --csv <file>` first.")
    return pd.read_csv(path, dtype={"post_id": str})


def load_stanford(path):
    """The release is a tab-separated Latin-1 text file."""
    raw = pd.read_csv(path, sep="\t" if str(path).endswith(".txt") else ",", encoding="latin-1")
    out = raw[list(STANFORD_COLUMNS)].rename(columns=STANFORD_COLUMNS)
    # Two malformed rows lack CourseType; recover it from the course name.
    area = out["course"].fillna("").astype(str).str.split("/").str[0]
    inferred = area.map(lambda a: a if a in ("Education", "Medicine") else
                        "Humanities" if a.startswith(("Humanities", "GlobalHealth")) else None)
    out["domain"] = out["domain"].fillna(inferred)
    return _clean(out)


def load_upenn(path):
    """UPenn urgency set (Svabensky et al., EDM 2023): 3,503 posts from nine MOOCs, urgency only.

    `path` is All_Courses_REDACTED_CODED.csv. It has no course column, so the course is recovered
    from the files in data-per-course/ next to it by matching (id, post_time). Ids repeat across
    courses, so post_id is built as upenn_<course>_<id>. Every post belongs to the test set."""
    path = Path(path)
    parts = [pd.read_csv(f)[["id", "post_time"]].assign(course=re.match(r"[a-z]+", f.name)[0])
             for f in sorted((path.parent / "data-per-course").glob("*_CODED.csv"))]
    raw = pd.read_csv(path).merge(pd.concat(parts).drop_duplicates(["id", "post_time"]), on=["id", "post_time"], how="left")
    course = raw["course"].fillna("unknown")
    return _clean(pd.DataFrame({
        "text": raw["post_text"], "post_id": "upenn_" + course + "_" + raw["id"].astype(str),
        "domain": course, "course": course, "created_at": pd.to_datetime(raw["post_time"], unit="s", errors="coerce"),
        "urgency": raw["Urgency_1_7"], "confusion": np.nan, "sentiment": np.nan})).assign(split="test")


def _clean(df):
    """Give every post a unique id, normalise white space and drop posts without text or urgency rating."""
    ids = df["post_id"].astype("string")
    missing = ids.isna() | (ids.str.strip() == "")
    ids = ids.mask(missing, "missing_" + pd.Series(range(len(df)), index=df.index).astype(str))
    ids = ids.mask(ids.duplicated(keep=False), ids + "_" + ids.groupby(ids).cumcount().astype(str))
    df = df.assign(post_id=ids.astype(str),
                   text=df["text"].fillna("").astype(str).map(lambda t: re.sub(r"\s+", " ", t).strip()),
                   **{d: pd.to_numeric(df[d], errors="coerce") for d in config.DIMS})
    return df[df["urgency"].notna() & (df["text"] != "")].reset_index(drop=True)


def split(df, dev_size=config.DEV_SIZE, test_size=config.TEST_SIZE, seed=config.SEED):
    """Stratify by domain and urgency band, so that rare urgent posts appear in every split."""
    rng = np.random.default_rng(seed)
    band = pd.cut(df["urgency"], [0, 3, 4.5, 8], labels=["low", "mid", "high"]).astype(str)
    strata = df["domain"].astype(str) + "|" + band
    order = np.empty(len(df), dtype=float)
    for _, idx in strata.groupby(strata).groups.items():
        order[list(idx)] = rng.permutation(len(idx)) / len(idx)
    # Interleave the strata: sorting by rank within the stratum gives a proportional sample.
    pos = df.assign(_r=order + rng.random(len(df)) * 1e-6).sort_values("_r").index.to_numpy()
    labels = np.array(["train"] * len(df), dtype=object)
    labels[pos[:test_size]] = "test"
    labels[pos[test_size:test_size + dev_size]] = "dev"
    return df.assign(split=labels)


def fewshot_examples(df, k=8, seed=config.SEED):
    """k posts from the training pool, spread across the urgency and confusion range: one random post
    per combination of rounded ratings, then k of these at random."""
    pool = df[(df["split"] == "train") & df["text"].str.len().between(40, 600)]
    key = pool["urgency"].round().astype(int).astype(str) + pool["confusion"].round().astype(int).astype(str)
    rng = np.random.default_rng(seed)
    picks = pd.DataFrame([g.iloc[rng.integers(len(g))] for _, g in pool.groupby(key)])
    return picks.sample(min(k, len(picks)), random_state=seed).sort_values("urgency")
