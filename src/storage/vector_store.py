from __future__ import annotations

from pathlib import Path
import json
import faiss
import numpy as np


class FaissVectorStore:
    def __init__(self, dim: int) -> None:
        self.index = faiss.IndexFlatIP(dim)  # cosine-like with normalized vectors
        self.ids: list[str] = []

    def add(self, ids: list[str], embeddings: np.ndarray) -> None:
        self.index.add(embeddings)
        self.ids.extend(ids)

    def save(self, index_path: str, ids_path: str) -> None:
        Path(index_path).parent.mkdir(parents=True, exist_ok=True)
        faiss.write_index(self.index, index_path)

        with open(ids_path, "w", encoding="utf-8") as f:
            json.dump(self.ids, f, indent=2)

    @classmethod
    def load(cls, index_path: str, ids_path: str) -> "FaissVectorStore":
        index = faiss.read_index(index_path)
        with open(ids_path, "r", encoding="utf-8") as f:
            ids = json.load(f)

        obj = cls(index.d)
        obj.index = index
        obj.ids = ids
        return obj

    def search(self, query_vector: np.ndarray, top_k: int = 5) -> list[dict]:
        scores, indices = self.index.search(query_vector.reshape(1, -1), top_k)
        results = []

        for score, idx in zip(scores[0], indices[0]):
            if idx == -1 or idx >= len(self.ids):
                continue
            results.append(
                {
                    "id": self.ids[idx],
                    "score": float(score),
                }
            )

        return results