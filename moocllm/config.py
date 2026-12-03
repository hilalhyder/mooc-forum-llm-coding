"""Project-wide settings."""
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
RUNS_DIR = ROOT / "runs"
RESULTS_DIR = ROOT / "results"

# Coding dimensions, all on the MOOCPosts scale from 1 to 7.
DIMS = ["urgency", "confusion", "sentiment"]

# A post is "positive" for a dimension (e.g. urgent) when its rating is above the midpoint.
MIDPOINT = 4.0

# Krippendorff's alpha (interval) of the best of three coder pairs per Stanford domain, as reported
# by the corpus authors. The best pair was chosen per variable, so typical agreement is lower.
HUMAN_ALPHA = {
    "Education": {"urgency": 0.142, "confusion": 0.034, "sentiment": 0.456},
    "Humanities": {"urgency": 0.517, "confusion": 0.325, "sentiment": 0.532},
    "Medicine": {"urgency": 0.625, "confusion": 0.322, "sentiment": 0.481},
}

# Stanford split; all other posts form the training pool.
DEV_SIZE = 500
TEST_SIZE = 3000
SEED = 13

# Bootstrap refits of the TF-IDF baseline. The spread of their predictions is the baseline's own
# uncertainty signal, its counterpart to the LLM's probabilities.
BASELINE_BOOT = 10

# Both models are Apache-2.0. "tp" is the number of GPUs (two T4 with 16 GB each, float16).
# Qwen3.5 "thinks" by default; this is switched off so that the first generated token is the rating.
MODELS = {
    "qwen9b": {"model": "Qwen/Qwen3.5-9B", "tp": 2, "chat_kwargs": {"enable_thinking": False},
               "engine_kwargs": {"limit_mm_per_prompt": {"image": 0, "video": 0}}},
    "olmo7b": {"model": "allenai/Olmo-3-7B-Instruct", "tp": 2},
}
