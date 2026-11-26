
from __future__ import annotations

from pathlib import Path
import os

import joblib
import numpy as np

from dotenv import load_dotenv
from google import genai
from google.genai import types

load_dotenv()


class KnowledgeVectorStore:

    def __init__(self, model_name="gemini-embedding-2"):

        api_key = os.getenv("GEMINI_API_KEY")

        if not api_key:
            raise ValueError("GEMINI_API_KEY not found in .env")

        self.model_name = model_name
        self.client = genai.Client(api_key=api_key)

        self.chunk_vectors = None
        self.chunks = []

        self.dimension = 768

    def encode(self, texts, task_type="RETRIEVAL_DOCUMENT"):

        all_embeddings = []

        for i in range(0, len(texts), 32):

            batch = texts[i:i + 32]

            response = self.client.models.embed_content(
                model=self.model_name,
                contents=batch,
                config=types.EmbedContentConfig(
                    task_type=task_type,
                    output_dimensionality=self.dimension
                )
            )

            embeddings = np.asarray(
                [e.values for e in response.embeddings],
                dtype=np.float32
            )

            all_embeddings.append(embeddings)

        embeddings = np.vstack(all_embeddings)

        norms = np.linalg.norm(
            embeddings, axis=1, keepdims=True
        )

        embeddings = embeddings / np.maximum(norms, 1e-12)

        return embeddings

    def build(self, chunks: list[dict]) -> None:

        self.chunks = chunks

        texts = [
            f"{c['topic']} {c['topic']} {c['content']}"
            for c in chunks
        ]

        self.chunk_vectors = self.encode(
            texts,
            task_type="RETRIEVAL_DOCUMENT"
        )

    def search(
        self,
        query: str,
        top_k: int = 3,
        recipe_id: int | None = None
    ) -> list[dict]:

        if self.chunk_vectors is None or not self.chunks:
            return []

        query_vector = self.encode(
            [query],
            task_type="RETRIEVAL_QUERY"
        )[0]

        similarities = self.chunk_vectors @ query_vector

        if recipe_id is not None:

            allowed = {
                i for i, c in enumerate(self.chunks)
                if c.get("recipe_id") == recipe_id
                or "recipe_id" not in c
            }

            similarities = np.array([
                s if i in allowed else -1.0
                for i, s in enumerate(similarities)
            ])

        top_indices = np.argsort(-similarities)[:top_k]

        return [
            {
                **self.chunks[i],
                "score": round(float(similarities[i]), 4)
            }
            for i in top_indices
            if similarities[i] > 0
        ]

    def save(self, path: Path) -> None:

        path.parent.mkdir(parents=True, exist_ok=True)

        joblib.dump(
            {
                "model_name": self.model_name,
                "dimension": self.dimension,
                "chunk_vectors": self.chunk_vectors,
                "chunks": self.chunks
            },
            path
        )

    @classmethod
    def load(cls, path: Path) -> "KnowledgeVectorStore":

        data = joblib.load(path)

        store = cls(
            model_name=data["model_name"]
        )

        store.dimension = data["dimension"]
        store.chunk_vectors = data["chunk_vectors"]
        store.chunks = data["chunks"]

        return store
