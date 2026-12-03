"""Fine-tuned RoBERTa-base with one regression head for the three ratings (Kaggle script, 2 x T4).

All settings were fixed in advance. There is no early stopping and no model selection, so the development
posts stay free for calibration, as for the other coders.

Fits, each with three seeds:
  all          trained on the whole Stanford training pool; predicts Stanford dev + test and UPenn
  no_<domain>  trained without one Stanford domain; predicts that domain's dev + test posts

Attach the bundle made by kaggle/make_bundle.py as a PRIVATE data set. Copy the resulting finetune/ folder
(one row per predicted post) to runs/finetune/.
"""
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer, get_linear_schedule_with_warmup, set_seed

MODEL, MAX_LEN, EPOCHS, BATCH, LR, WARMUP, WEIGHT_DECAY = "FacebookAI/roberta-base", 256, 3, 32, 2e-5, 0.1, 0.01
SEEDS = (13, 14, 15)
DIMS = ["urgency", "confusion", "sentiment"]
JOBS = [(fit, s) for s in SEEDS for fit in ("all", "no_Education", "no_Humanities", "no_Medicine")]
OUT = Path("/kaggle/working/finetune")
SCRIPT = globals().get("__file__", "/kaggle/src/script.py")  # Kaggle may run the code without a file name


def find(name):
    """Folder of a file or folder in the attached data sets (Kaggle mounts them as links)."""
    return next(Path(r) for r, dirs, files in os.walk("/kaggle/input", followlinks=True) if name in dirs + files)


def load():
    folder = find("stanford_split.csv")
    return [pd.read_csv(folder / f"{n}_split.csv", dtype={"post_id": str}).assign(dataset=n) for n in ("stanford", "upenn")]


def run_job(fit, seed, st, up):
    set_seed(seed)
    train, held = st[st["split"] == "train"], st[st["split"] != "train"]
    if fit == "all":
        target = pd.concat([held, up])
    else:
        domain = fit.removeprefix("no_")
        train, target = train[train["domain"] != domain], held[held["domain"] == domain]
    Y = train[DIMS].to_numpy(np.float32)
    mean, sd = Y.mean(0), Y.std(0)
    Y = torch.tensor((Y - mean) / sd)
    tok = AutoTokenizer.from_pretrained(MODEL)
    model = AutoModelForSequenceClassification.from_pretrained(MODEL, num_labels=len(DIMS), problem_type="regression").float().cuda()
    no_decay = ("bias", "LayerNorm.weight")
    optimizer = torch.optim.AdamW([
        {"params": [p for n, p in model.named_parameters() if not n.endswith(no_decay)], "weight_decay": WEIGHT_DECAY},
        {"params": [p for n, p in model.named_parameters() if n.endswith(no_decay)], "weight_decay": 0.0}], lr=LR)
    texts = train["text"].tolist()
    steps = EPOCHS * ((len(texts) + BATCH - 1) // BATCH)
    schedule = get_linear_schedule_with_warmup(optimizer, int(WARMUP * steps), steps)
    scaler, rng = torch.amp.GradScaler("cuda"), np.random.default_rng(seed)

    def forward(batch):
        enc = tok(batch, truncation=True, max_length=MAX_LEN, padding=True, return_tensors="pt").to("cuda")
        with torch.autocast("cuda", dtype=torch.float16):
            return model(**enc).logits.float()

    start = time.time()
    model.train()
    for epoch in range(EPOCHS):
        order, total = rng.permutation(len(texts)), 0.0
        for i in range(0, len(order), BATCH):
            b = order[i:i + BATCH]
            loss = torch.nn.functional.mse_loss(forward([texts[j] for j in b]), Y[b].cuda())
            optimizer.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(optimizer)
            scaler.update()
            schedule.step()
            total += loss.item() * len(b)
        print(f"[{fit} s{seed}] epoch {epoch + 1} loss {total / len(order):.4f} {(time.time() - start) / 60:.1f} min", flush=True)
    model.eval()
    texts = target["text"].tolist()
    with torch.no_grad():
        scores = np.vstack([forward(texts[i:i + 64]).cpu().numpy() for i in range(0, len(texts), 64)]) * sd + mean
    result = target[["dataset", "post_id", "split"]].reset_index(drop=True)
    result[[f"{d}_score" for d in DIMS]] = scores
    result.to_csv(OUT / f"{fit}_s{seed}.csv", index=False)


def main():
    """One worker process per GPU; the jobs are split between them."""
    if "FT_WORKER" in os.environ:
        i, n = map(int, os.environ["FT_WORKER"].split("/"))
        st, up = load()
        for fit, seed in JOBS[i::n]:
            run_job(fit, seed, st, up)
        return
    OUT.mkdir(parents=True, exist_ok=True)
    n = torch.cuda.device_count()
    workers = [subprocess.Popen([sys.executable, SCRIPT], env={**os.environ, "FT_WORKER": f"{i}/{n}", "CUDA_VISIBLE_DEVICES": str(i),
                                                                 "TOKENIZERS_PARALLELISM": "false"}) for i in range(n)]
    sys.exit(max(w.wait() for w in workers))


if __name__ == "__main__":
    main()
