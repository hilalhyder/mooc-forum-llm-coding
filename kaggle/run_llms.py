"""All language model runs of the paper, as a Kaggle script (accelerator: 2 x T4, internet on).

Attach the bundle made by kaggle/make_bundle.py as a PRIVATE data set and keep the script private too: the
output refers to single posts. Set MODEL, run once per model, and unpack the resulting runs.zip in the
project folder. The weekly GPU quota may require splitting RUNS over several sessions.
"""
import os
import os
import shutil
import subprocess
import sys
from pathlib import Path

MODEL = "qwen9b"  # or "olmo7b"
VLLM = "0.33.0"  # used for the runs fs13, fs14 and fs15; 0.34.0 could not load Qwen on Kaggle's T4 machines
WORK = Path("/kaggle/working/project")
SCRIPT = globals().get("__file__", "/kaggle/src/script.py")  # Kaggle may run the code without a file name

# (name of the prompt, seed of the few-shot examples or None, read-out, data set, split)
RUNS = [(p, s, "dist", ds, split) for p, s in (("zeroshot", None), ("fewshot", 13))
        for ds, split in (("stanford", "dev"), ("stanford", "test"), ("upenn", "test")) if (p, ds) != ("zeroshot", "upenn")]
if MODEL == "qwen9b":
    RUNS += [("fewshot", 13, "samples", "stanford", split) for split in ("dev", "test")]
    RUNS += [("fs13", 13, "dist", "stanford", "dev")]  # control: the first example set once more
    RUNS += [(f"fs{s}", s, "dist", ds, split) for s in (14, 15) for ds, split in (("stanford", "dev"), ("stanford", "test"), ("upenn", "test"))]


def find(name):
    """Folder of a file or folder in the attached data sets (Kaggle mounts them as links)."""
    return next(Path(r) for r, dirs, files in os.walk("/kaggle/input", followlinks=True) if name in dirs + files)


def worker():
    from moocllm import config, data, vllm_runner
    stanford = data.load_split("stanford")
    llm = vllm_runner.load_model(config.MODELS[MODEL])  # loaded once for all runs
    for prompt, seed, method, dataset, split in RUNS:
        df = data.load_split(dataset)
        vllm_runner.run(f"{dataset}_{MODEL}_{prompt}_{split}_{method}", MODEL, "zeroshot" if seed is None else "fewshot",
                        df[df["split"] == split], method, examples=None if seed is None else data.fewshot_examples(stanford, seed=seed), llm=llm)


def main():
    shutil.copytree(find("moocllm"), WORK)  # Kaggle unpacks the uploaded bundle
    shutil.copyfile(SCRIPT, WORK / "run_llms.py")
    subprocess.run(f'pip install -q "vllm=={VLLM}" && pip uninstall -y -q torchaudio', shell=True, check=True)
    code = subprocess.run([sys.executable, "run_llms.py", "worker"], cwd=WORK).returncode
    shutil.make_archive("/kaggle/working/runs", "zip", WORK, "runs")
    shutil.rmtree(WORK)  # do not leave the posts in the output
    sys.exit(code)


if __name__ == "__main__":
    worker() if "worker" in sys.argv else main()
