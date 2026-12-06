# Knowing When to Ask a Human

Code for the paper *Knowing When to Ask a Human: Confidence-Aware Coding of MOOC Forum Posts with Open-Weight
Language Models* by Hilal Ahmad Khanday.

Two open-weight language models (Qwen3.5-9B and OLMo-3-7B-Instruct) rate forum posts for urgency, confusion and
sentiment. The ratings are calibrated on a few hundred labelled posts, and signals learned on the same posts decide
which posts should go to a human.

## What is not included

This repository contains **no forum posts and nothing that refers to a single post**: no model outputs per post, no
embeddings, no prompts with example posts. The posts were written by learners. Please get them from their original
sources, follow the terms given there, and do not add them to a fork.

| Data | Source | Save as |
|---|---|---|
| Stanford MOOCPosts (Agrawal and Paepcke) | [archived data set page](https://web.archive.org/web/20220908024430/https://datastage.stanford.edu/StanfordMoocPosts/) | `data/raw/stanfordMOOCForumPostsSet.txt` |
| UPenn urgency set (Švábenský et al., EDM 2023) | [pcla-code/forum-posts-urgency](https://github.com/pcla-code/forum-posts-urgency) | `data/raw/upenn/` (`All_Courses_REDACTED_CODED.csv` and the folder `data-per-course`) |
| Coding instructions of the Stanford project | same page as the corpus | `data/raw/stanford_coders/codebook.txt`, see below |

**The codebook file.** The system prompt quotes the coding instructions that the Stanford coders received. Their text
belongs to its authors, so you have to copy it yourself. `codebook.txt` contains, separated by empty lines:

1. for SENTIMENT, CONFUSION and URGENCY, in this order: the definition of the scale, starting with the name in capital
   letters, followed by one line per anchor (two spaces, then `1 = ...` to `7 = ...`);
2. the line `Examples from the coding instructions:`;
3. the eight example posts, each as `Ex. 1: <post>` followed by a line `Sentiment: <n>  Confusion: <n>  Urgency: <n>`.

The program compares the file with a checksum of the original and warns if they differ. Small differences in line
breaks are enough for the warning and should matter little, but we have not tested this.

## Results

`results/` holds the aggregate results of the paper. The tables and figures come from these files:

| In the paper | Made from |
|---|---|
| Table 1 (data) | the split files |
| Table 2 (main results) | `supervised/`, `stanford/agreement.csv`, `stanford/triage.csv` |
| Table 3 (confidence signals) | `stanford/selective.csv`, `upenn/selective.csv` |
| Table 4 (hand-off) | `handoff/handoff.csv` |
| Table 5 (number of labelled posts) | `label_budget/repeats.csv` |
| Table 6 (few-shot examples) | `fewshot_sets/` |
| Section 5.5, AUC of each example set on the development posts | `fewshot_sets/ranking.csv` (rows `stanford dev`) |
| Figure 1 (domains) | `stanford/agreement_by_domain.csv` |
| Figure 2 (risk and coverage) | `stanford/risk_coverage.csv` |
| Contamination check, digit probabilities | `contamination/summary.json`, `digit_mass/` |

In these files `stanford_qwen9b_fewshot_test_dist` means: Stanford data, Qwen3.5-9B, few-shot prompt, test posts,
distribution read-out (`samples`: five sampled answers). `tfidf`, `emb` and `roberta` are the supervised models;
`_lodo` means trained without the test post's domain, `_500` trained on the 500 development posts only.

## Running it

Python 3.12 or newer.

```bash
pip install -r requirements.txt
python -m pytest          # uses invented posts; needs no data and no GPU
```

**1. Prepare the data**

```bash
python -m moocllm prepare --dataset stanford --csv data/raw/stanfordMOOCForumPostsSet.txt
python -m moocllm prepare --dataset upenn --csv data/raw/upenn/All_Courses_REDACTED_CODED.csv
```

**2. GPU runs.** We used Kaggle's free notebooks with two NVIDIA T4.

* `python kaggle/make_bundle.py` packs code and data. Upload the bundle as a **private** data set.
* `kaggle/run_llms.py` makes all language model runs. Unpack its output into `runs/`.
* `kaggle/finetune_roberta.py` trains the RoBERTa baseline. Copy its output to `runs/finetune/`.

On your own GPU machine with vLLM, single runs can be started directly, for example:

```bash
python -m moocllm run --dataset stanford --model qwen9b --strategy fewshot --split dev
```

**3. Evaluation.** Runs on an ordinary computer. `embed_posts` also needs `pip install sentence-transformers`.

```bash
python -m analysis.embed_posts
python -m moocllm report --dataset stanford --runs stanford_qwen9b_zeroshot_test_dist stanford_qwen9b_fewshot_test_dist stanford_qwen9b_fewshot_test_samples stanford_olmo7b_zeroshot_test_dist stanford_olmo7b_fewshot_test_dist
python -m moocllm report --dataset upenn --runs upenn_qwen9b_fewshot_test_dist upenn_olmo7b_fewshot_test_dist
python -m analysis.supervised
python -m analysis.handoff
python -m analysis.label_budget
python -m analysis.fewshot_sets
python -m analysis.tables_figures      # writes paper/tables and paper/figures
```

`analysis/contamination.py` and `analysis/digit_mass.py` are separate checks. The first one sends 20-word excerpts of
posts to the public infini-gram service; do not use it with data that must not leave your institution.

## Where to find what

| File | Content |
|---|---|
| `moocllm/data.py` | loading, splitting, drawing few-shot examples |
| `moocllm/prompts.py`, `moocllm/vllm_runner.py` | prompts and the two ways of reading out a rating |
| `moocllm/aggregate.py` | one prediction and the models' own confidence signals per post |
| `moocllm/calibrate.py` | calibration and the error estimates learned on the development posts |
| `moocllm/metrics.py`, `moocllm/triage.py` | alpha, gap closed, triage simulation |
| `moocllm/report.py`, `analysis/` | the analyses of the paper |

## Licence

The code is under the MIT licence (see `LICENSE`). The licence does not cover the corpora or the coding instructions.
