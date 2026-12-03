"""Training-data contamination check against open pre-training corpora (infini-gram API).

ATTENTION: this sends 20-word excerpts of posts to a public service. Do not use it with data that must not
leave your institution.

For a random sample of test posts we take two 20-word spans (start and middle of the post) and
count exact occurrences in full-text indexes of open training corpora. A post counts as found if
either span occurs at least once. Controls:
  positive  well-known public texts that must be found (checks that the method can detect text)
  negative  the same post spans with their words shuffled (expected never to be found)
We also search for the column headers of the two released data files, which would appear if the
files themselves had been crawled.

    python -m analysis.contamination   ->  results/contamination/summary.json

hits.csv and cache.jsonl in the same folder quote posts; they are for checking hits by hand and stay private.
"""
import json
import random
import threading
import time
from concurrent.futures import ThreadPoolExecutor

import pandas as pd
import requests

from moocllm import config, data

OUT = config.RESULTS_DIR / "contamination"
API = "https://api.infini-gram.io/"
INDEXES = {
    "v4_olmo-2-0325-32b-instruct_llama": "OLMo 2 full training data (pre-, mid- and post-training)",
    "v4_olmo-mix-1124_llama": "OLMo-mix-1124 (OLMo 2 pre-training)",
    "v4_dclm-baseline_llama": "DCLM-baseline (filtered Common Crawl)",
    "v4_dolma-v1_7_llama": "Dolma 1.7",
    "v4_rpj_llama_s4": "RedPajama",
    "v4_piletrain_llama": "The Pile (train)",
    "v4_c4train_llama": "C4 (train)",
}
N_POSTS, SPAN, SEED = 200, 20, 13
POSITIVE = [
    "It was the best of times, it was the worst of times, it was the age of wisdom, it was the age of foolishness",
    "We hold these truths to be self-evident, that all men are created equal, that they are endowed by their Creator with certain unalienable Rights",
    "Four score and seven years ago our fathers brought forth on this continent, a new nation, conceived in Liberty",
    "To be, or not to be, that is the question: Whether 'tis nobler in the mind to suffer the slings and arrows of outrageous fortune",
]
HEADERS = ["Opinion(1/0) Question(1/0) Answer(1/0) Sentiment(1-7) Confusion(1-7) Urgency(1-7) CourseType",
           "Urgency(1-7) CourseType forum_post_id course_display_name",
           "post_text Urgency_1_7"]
CACHE = OUT / "cache.jsonl"
_cache = {}
_lock = threading.Lock()


def count(index, text, tries=7):
    key = f"{index}\t{text}"
    if key in _cache:
        return _cache[key]
    for k in range(tries):
        try:
            r = requests.post(API, json={"index": index, "query_type": "count", "query": text}, timeout=90).json()
            if "count" not in r:  # error or throttling reply: retry
                raise RuntimeError(str(r)[:120])
            c = int(r["count"])
            with _lock, open(CACHE, "a", encoding="utf-8") as f:
                f.write(json.dumps({"key": key, "count": c}) + "\n")
            _cache[key] = c
            return c
        except Exception as e:  # back off and retry
            if k == tries - 1:
                print("failed:", index, ascii(text[:40]), ascii(str(e)[:80]), flush=True)
                return None
            time.sleep(min(2 ** k, 30))


def spans(text, rng):
    w = text.split()
    if len(w) < SPAN + 10:
        return None
    mid = len(w) // 2 - SPAN // 2
    return " ".join(w[:SPAN]), " ".join(w[mid:mid + SPAN]), " ".join(rng.sample(w[mid:mid + SPAN], SPAN))


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    if CACHE.exists():  # resume: reuse counts from an interrupted run
        for line in CACHE.read_text(encoding="utf-8").splitlines():
            try:  # skip a line garbled by an interrupted write
                d = json.loads(line)
                _cache[d["key"]] = d["count"]
            except (ValueError, KeyError):
                pass
        print(len(_cache), "cached counts", flush=True)
    rng = random.Random(SEED)
    queries = []
    for ds in ("stanford", "upenn"):
        df = data.load_split(ds)
        df = df[df["split"] == "test"]
        df = df[df["text"].str.split().str.len() >= SPAN + 10].sample(N_POSTS, random_state=SEED)
        for _, r in df.iterrows():
            start, mid, shuf = spans(r["text"], rng)
            queries += [(ds, r["post_id"], "start", start), (ds, r["post_id"], "middle", mid),
                        (ds, r["post_id"], "shuffled", shuf)]
    queries += [("control", f"positive_{i}", "positive", t) for i, t in enumerate(POSITIVE)]
    queries += [("control", f"header_{i}", "header", t) for i, t in enumerate(HEADERS)]
    jobs = [(idx, *q) for idx in INDEXES for q in queries]
    print(len(jobs), "queries", flush=True)
    with ThreadPoolExecutor(2) as pool:
        counts = list(pool.map(lambda j: count(j[0], j[4]), jobs))
    hits = pd.DataFrame([{"index": j[0], "dataset": j[1], "post_id": j[2], "span": j[3], "text": j[4], "count": c}
                         for j, c in zip(jobs, counts)])
    hits.to_csv(OUT / "hits.csv", index=False)

    summary = {"n_posts_per_dataset": N_POSTS, "span_words": SPAN, "indexes": {}}
    for idx, name in INDEXES.items():
        h = hits[hits["index"] == idx]
        row = {"corpus": name, "failed_queries": int(h["count"].isna().sum())}
        for ds in ("stanford", "upenn"):
            p = h[(h.dataset == ds) & h.span.isin(["start", "middle"])]
            found = p.groupby("post_id")["count"].max().fillna(0) > 0
            row[f"{ds}_posts_found"] = int(found.sum())
            row[f"{ds}_shuffled_found"] = int((h[(h.dataset == ds) & (h.span == "shuffled")]["count"].fillna(0) > 0).sum())
        row["positive_controls_found"] = int((h[h.span == "positive"]["count"].fillna(0) > 0).sum())
        row["positive_controls_total"] = len(POSITIVE)
        row["file_headers_found"] = int((h[h.span == "header"]["count"].fillna(0) > 0).sum())
        summary["indexes"][idx] = row
    (OUT / "summary.json").write_text(json.dumps(summary, indent=1))
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
