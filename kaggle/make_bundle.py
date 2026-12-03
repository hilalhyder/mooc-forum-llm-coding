"""Pack the code, the split files and the codebook for upload as a PRIVATE Kaggle data set.

    python kaggle/make_bundle.py   ->  kaggle/bundle.zip
"""
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
FILES = [*sorted((ROOT / "moocllm").glob("*.py")), ROOT / "data/stanford_split.csv", ROOT / "data/upenn_split.csv",
         ROOT / "data/raw/stanford_coders/codebook.txt"]

if __name__ == "__main__":
    with zipfile.ZipFile(ROOT / "kaggle" / "bundle.zip", "w", zipfile.ZIP_DEFLATED) as z:
        for f in FILES:
            z.write(f, f.relative_to(ROOT).as_posix())
    print(f"Wrote kaggle/bundle.zip ({len(FILES)} files). It contains forum posts: keep it private.")
