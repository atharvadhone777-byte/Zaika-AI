from __future__ import annotations

import os
import time
from pathlib import Path

import joblib
import numpy as np
from dotenv import load_dotenv
from google import genai
from google.genai import types

load_dotenv()

class KnowledgeVectorStore:
    def __init__(self, model_name: str | None = None):
        api_key = os.getenv("GEMINI_API_KEY")
        if not api_key:
            raise ValueError("GEMINI_API_KEY not found in .env")

        self.model_name = model_name or os.getenv("GEMINI_EMBEDDING_MODEL", "gemini-embedding-2")
        self.client = genai.Client(api_key=api_key)
        self.chunk_vectors = None
        self.chunks: list[dict] = []
        self.dimension = 768

    def _embed_one(self, text: str, task_type: str) -> np.ndarray:
        # Retry with backoff so a rate-limit (429) or a brief network error
        # does not abort a 272-chunk build halfway through.
        last_err = None
        for attempt in range(6):
            try:
                resp = self.client.models.embed_content(
                    model=self.model_name,
                    contents=text,                  # ONE text per call
                    config=types.EmbedContentConfig(
                        task_type=task_type,
                        output_dimensionality=self.dimension,
                    ),
                )
                return np.asarray(resp.embeddings[0].values, dtype=np.float32)
            except Exception as e:
                last_err = e
                wait = min(2 ** attempt * 2, 60)
                print(f"  embed failed ({type(e).__name__}: {str(e)[:120]}); retrying in {wait}s")
                time.sleep(wait)
        raise RuntimeError(f"Embedding failed after retries: {last_err}")

    def encode(self, texts: list[str], task_type: str = "RETRIEVAL_DOCUMENT") -> np.ndarray:
        # One text per call (gemini-embedding-2 merges a list into ONE vector).
        rows = []
        for i, t in enumerate(texts, 1):
            rows.append(self._embed_one(t, task_type))
            if len(texts) > 1 and i % 10 == 0:
                print(f"  embedded {i}/{len(texts)}")
        vecs = np.vstack(rows)
        norms = np.linalg.norm(vecs, axis=1, keepdims=True)
        return vecs / np.maximum(norms, 1e-12)

    def build(self, chunks: list[dict]) -> None:
        self.chunks = chunks
        texts = [f"{c['topic']}\n{c['content']}" for c in chunks]
        self.chunk_vectors = self.encode(texts, "RETRIEVAL_DOCUMENT")
        assert len(self.chunk_vectors) == len(self.chunks), "vector/chunk count mismatch"

    def search(self, query: str, top_k: int = 4, recipe_id: int | None = None) -> list[dict]:
        if self.chunk_vectors is None or not self.chunks:
            return []
        if len(self.chunk_vectors) != len(self.chunks):
            raise RuntimeError("Vector store is corrupt (vectors != chunks). Rebuild it.")

        q = self.encode([query], "RETRIEVAL_QUERY")[0]
        sims = self.chunk_vectors @ q

        if recipe_id is not None:
            mask = np.array([
                (c.get("recipe_id") == recipe_id) or ("recipe_id" not in c)
                for c in self.chunks
            ])
            sims = np.where(mask, sims, -1.0)

        idx = np.argsort(-sims)[:top_k]
        return [{**self.chunks[i], "score": round(float(sims[i]), 4)} for i in idx if sims[i] > 0]

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump({
            "model_name": self.model_name,
            "dimension": self.dimension,
            "chunk_vectors": self.chunk_vectors,
            "chunks": self.chunks,
        }, path)

    @classmethod
    def load(cls, path: Path) -> "KnowledgeVectorStore":
        data = joblib.load(path)
        store = cls(model_name=data["model_name"])
        store.dimension = data["dimension"]
        store.chunk_vectors = data["chunk_vectors"]
        store.chunks = data["chunks"]
        if len(store.chunk_vectors) != len(store.chunks):
            raise RuntimeError(
                f"rag_knowledge_store.joblib is corrupt: {len(store.chunk_vectors)} vectors "
                f"for {len(store.chunks)} chunks. Re-run: python -m rag.build_knowledge_base"
            )
        return store
