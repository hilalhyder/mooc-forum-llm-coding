"""Prompt construction.

The scale definitions and the eight worked examples come from the coding instructions of the
Stanford MOOCPosts project, so the model receives what the human coders received. That text belongs
to its authors and quotes real learners, so it is not part of this repository: it is read from
data/raw/stanford_coders/codebook.txt (see the README). Only the framing is ours.
"""
import hashlib
import json
import warnings

import pandas as pd

from . import config

CODEBOOK_FILE = config.DATA_DIR / "raw" / "stanford_coders" / "codebook.txt"
CODEBOOK_SHA256 = "5b806fc35e4f09141dcc88115d904f0ae7d2d20e2cdcc1c137c7bf9b84f6c4b9"  # of the text used in the paper

INTRO = """You are coding learner posts from MOOC discussion forums for a learning-analytics study.
Rate each post on three 1-7 scales. Judge only from the post text."""
CONFIDENCE = """For each dimension also give your confidence (0-100) that your rating is within one point of
what a trained human coder would give."""

STRATEGIES = ["zeroshot", "fewshot"]


def codebook():
    if not CODEBOOK_FILE.exists():
        raise FileNotFoundError(f"{CODEBOOK_FILE} is missing. The README explains how to create it.")
    text = CODEBOOK_FILE.read_text(encoding="utf-8").strip()
    if hashlib.sha256(text.encode("utf-8")).hexdigest() != CODEBOOK_SHA256:
        warnings.warn("codebook.txt differs from the text used in the paper; results may differ.")
    return text


def system_prompt(strategy, examples=None):
    """The same for every post of a run: the codebook and, for "fewshot", examples with gold ratings."""
    if strategy not in STRATEGIES:
        raise ValueError(f"unknown strategy {strategy!r}")
    parts = [f"{INTRO}\n\n{codebook()}\n\n{CONFIDENCE}"]
    if strategy == "fewshot":
        lines = ["", "Examples coded by trained human coders:"]
        for _, ex in examples.iterrows():
            labels = {d: int(round(ex[d])) for d in config.DIMS if pd.notna(ex[d])}
            lines.append(f"<post>{ex['text']}</post>\nRatings: {json.dumps(labels)}")
        parts.append("\n\n".join(lines))
    parts.append("\nRespond with JSON only.")
    return "\n".join(parts)


def user_message(text):
    return f"<post>{text}</post>"


def output_schema():
    """JSON schema of a sampled answer: a rating and a stated confidence per dimension."""
    props = {}
    for d in config.DIMS:
        props[d] = {"type": "integer", "enum": [1, 2, 3, 4, 5, 6, 7]}
        props[f"{d}_confidence"] = {"type": "integer", "description": "0-100"}
    return {"type": "object", "properties": props, "required": list(props), "additionalProperties": False}
