"""Sentence embeddings of all posts, computed locally. Only the model is downloaded; no post leaves the machine.

    python -m analysis.embed_posts   ->  data/embeddings/{stanford,upenn}.npz   (needs sentence-transformers)
"""
import numpy as np

from moocllm import config, data

MODEL, MAX_TOKENS = "BAAI/bge-base-en-v1.5", 256
FOLDER = config.DATA_DIR / "embeddings"


def load(name, post_ids):
    """Embeddings in the order of post_ids."""
    z = np.load(FOLDER / f"{name}.npz")
    row = {p: i for i, p in enumerate(z["post_id"])}
    return z["X"].astype(np.float64)[[row[p] for p in post_ids]]


def main():
    from sentence_transformers import SentenceTransformer
    FOLDER.mkdir(parents=True, exist_ok=True)
    model = SentenceTransformer(MODEL, device="cpu")
    model.max_seq_length = MAX_TOKENS
    for name in ("upenn", "stanford"):
        df = data.load_split(name)
        X = model.encode(df["text"].tolist(), batch_size=32, normalize_embeddings=True, show_progress_bar=True)
        np.savez_compressed(FOLDER / f"{name}.npz", post_id=df["post_id"].to_numpy(str), X=X.astype(np.float32))
        print(name, X.shape)


if __name__ == "__main__":
    main()
