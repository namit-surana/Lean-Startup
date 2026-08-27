"""Toy IVF index: cluster embeddings, search nprobe buckets, compare to brute-force."""

from __future__ import annotations

import argparse
import time

import numpy as np
from sentence_transformers import SentenceTransformer
from sklearn.cluster import KMeans

from lean_startup_copilot.embed import MODEL_NAME
from lean_startup_copilot.retrieve import load_index, retrieve_top_k_ids


def l2_normalize(x: np.ndarray, axis: int = -1) -> np.ndarray:
    norms = np.linalg.norm(x, axis=axis, keepdims=True)
    norms = np.maximum(norms, 1e-12)
    return x / norms


class ToyIVF:
    def __init__(self, nlist: int = 32, nprobe: int = 4, random_state: int = 42):
        self.nlist = nlist
        self.nprobe = nprobe
        self.random_state = random_state
        self.centroids: np.ndarray | None = None
        self.inverted: dict[int, np.ndarray] = {}
        self.embeddings: np.ndarray | None = None

    def build(self, embeddings: np.ndarray) -> None:
        self.embeddings = l2_normalize(embeddings.astype(np.float32))
        km = KMeans(n_clusters=self.nlist, n_init=10, random_state=self.random_state)
        labels = km.fit_predict(self.embeddings)
        self.centroids = l2_normalize(km.cluster_centers_.astype(np.float32))
        self.inverted = {
            c: np.where(labels == c)[0].astype(np.int64) for c in range(self.nlist)
        }

    def search(self, query: np.ndarray, k: int = 5) -> list[int]:
        assert self.embeddings is not None and self.centroids is not None
        q = l2_normalize(query.astype(np.float32).reshape(1, -1))[0]
        centroid_sims = self.centroids @ q
        probe = np.argsort(centroid_sims)[::-1][: self.nprobe]
        candidate_ids = np.concatenate([self.inverted[int(c)] for c in probe])
        if candidate_ids.size == 0:
            return []
        cand_vecs = self.embeddings[candidate_ids]
        sims = cand_vecs @ q
        top = np.argsort(sims)[::-1][:k]
        return candidate_ids[top].tolist()


def recall_at_k(approx: list[int], truth: list[int]) -> float:
    if not truth:
        return 0.0
    return len(set(approx) & set(truth)) / len(truth)


def main() -> None:
    parser = argparse.ArgumentParser(description="Toy IVF vs brute-force benchmark")
    parser.add_argument("--nlist", type=int, default=32)
    parser.add_argument("--nprobe", type=int, default=4)
    parser.add_argument("--k", type=int, default=5)
    parser.add_argument(
        "--queries",
        nargs="*",
        default=[
            "What went wrong at IMVU early on?",
            "vanity metrics vs actionable metrics",
            "smallest experiment to learn from customers MVP",
            "structured course correction pivot",
            "rebuild product after failed launch talk to users",
        ],
    )
    args = parser.parse_args()

    chunks, embeddings = load_index()
    model = SentenceTransformer(MODEL_NAME)

    ivf = ToyIVF(nlist=args.nlist, nprobe=args.nprobe)
    t0 = time.perf_counter()
    ivf.build(embeddings)
    build_s = time.perf_counter() - t0
    print(f"IVF build: nlist={args.nlist} nprobe={args.nprobe} in {build_s:.2f}s")
    print(f"chunks={len(chunks)} dim={embeddings.shape[1]}")

    recalls: list[float] = []
    brute_times: list[float] = []
    ivf_times: list[float] = []

    for q in args.queries:
        qv = model.encode(q)

        t0 = time.perf_counter()
        truth = retrieve_top_k_ids(qv, embeddings, k=args.k)
        brute_times.append(time.perf_counter() - t0)

        t0 = time.perf_counter()
        approx = ivf.search(np.asarray(qv), k=args.k)
        ivf_times.append(time.perf_counter() - t0)

        r = recall_at_k(approx, truth)
        recalls.append(r)
        print(f"\nQ: {q}")
        print(f"  brute ids: {truth}")
        print(f"  ivf   ids: {approx}")
        print(f"  recall@{args.k}: {r:.2f}")

    print("\n=== summary ===")
    print(f"mean recall@{args.k}: {sum(recalls)/len(recalls):.3f}")
    print(f"mean brute time: {sum(brute_times)/len(brute_times)*1000:.2f} ms")
    print(f"mean IVF time:   {sum(ivf_times)/len(ivf_times)*1000:.2f} ms")


if __name__ == "__main__":
    main()
