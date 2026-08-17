from pathlib import Path
import json
import numpy as np
from sentence_transformers import SentenceTransformer
from lean_startup_copilot.chunking import chunk_text
MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"

def embed_chunks(chunks: list[str], model_name: str = MODEL_NAME) -> np.ndarray:
    model = SentenceTransformer(model_name)   # what goes here?
    vectors = model.encode(chunks, show_progress_bar=True)
    return np.asarray(vectors, dtype=np.float32)

def save_index(records: list[dict], embeddings: np.ndarray, out_dir: str | Path = "artifacts") -> None:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    texts = [r["text"] for r in records]
    np.save(out_dir / "embeddings.npy", embeddings)

    # Q3: save plain texts for BM25/retrieve compatibility
    with open(out_dir / "chunks.json", "w", encoding="utf-8") as f:
        json.dump(texts, f, ensure_ascii=False, indent=2)

    # Q4: save full records (with headings)
    with open(out_dir / "chunks_meta.json", "w", encoding="utf-8") as f:
        json.dump(records, f, ensure_ascii=False, indent=2)

if __name__ == "__main__":
    raw_path = Path("artifacts/raw_text.txt")
    text = raw_path.read_text(encoding="utf-8")

    chunks = chunk_text(text)
    embeddings = embed_chunks(chunks)
    save_index(chunks, embeddings)

    print("num chunks:", len(chunks))
    print(embeddings.shape)