from __future__ import annotations

import os
from pathlib import Path

import numpy as np
from huggingface_hub import snapshot_download
from sentence_transformers import SentenceTransformer


class Embedder:
    def __init__(self, model_name: str) -> None:
        project_root = Path(__file__).resolve().parents[2]

        self.models_root = project_root / "models"
        self.hf_cache_dir = self.models_root / "hf_cache"
        self.local_model_dir = self.models_root / "sentence_transformers" / "all-MiniLM-L6-v2"

        self.models_root.mkdir(parents=True, exist_ok=True)
        self.hf_cache_dir.mkdir(parents=True, exist_ok=True)
        self.local_model_dir.parent.mkdir(parents=True, exist_ok=True)

        os.environ["HF_HOME"] = str(self.hf_cache_dir)
        os.environ["HUGGINGFACE_HUB_CACHE"] = str(self.hf_cache_dir)
        os.environ["TRANSFORMERS_CACHE"] = str(self.hf_cache_dir)

        model_marker = self.local_model_dir / "modules.json"
        
        if not model_marker.exists():
            print("Downloading embedding model into project folder...")

            snapshot_download(
                repo_id=model_name,
                local_dir=str(self.local_model_dir),
                local_dir_use_symlinks=False,
                cache_dir=str(self.hf_cache_dir),
            )

            print(f"Model downloaded to: {self.local_model_dir}")
        else:
            print(f"Loading existing local model from: {self.local_model_dir}")

        # ✅ Correct assignment
        self.model = SentenceTransformer(str(self.local_model_dir))

        # ✅ Sanity check + store dimension
        test_vec = self.model.encode("test")
        self.dimension = len(test_vec)

    def encode_texts(self, texts: list[str], batch_size: int = 16) -> np.ndarray:
        vectors = self.model.encode(
            texts,
            batch_size=batch_size,
            convert_to_numpy=True,
            show_progress_bar=True,
            normalize_embeddings=True,
        )
        return vectors.astype("float32")