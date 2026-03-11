"""Chroma MCP RAG stub for future compliance retrieval.

This module now supports real retrieval from a local Chroma collection while
still behaving like a stub when the vector store is unavailable.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Any

import chromadb
from chromadb.config import Settings
from sentence_transformers import SentenceTransformer


@dataclass
class RAGResult:
    """Result container returned by the stub retrieval service."""

    query: str
    top_k: int
    documents: list[dict[str, Any]]
    status: str
    message: str


class ChromaMCPStub:
    """Chroma-backed retrieval with safe fallback behavior."""

    def __init__(self) -> None:
        self.persist_dir = os.environ.get(
            "CHROMA_PERSIST_DIR",
            os.path.join(os.path.dirname(__file__), "chroma_db"),
        )
        self.collection_name = os.environ.get("CHROMA_COLLECTION", "nsir_standards")
        self.embedding_model_name = os.environ.get(
            "RAG_EMBEDDING_MODEL",
            "sentence-transformers/all-MiniLM-L6-v2",
        )
        self._client: chromadb.PersistentClient | None = None
        self._collection = None
        self._embedder: SentenceTransformer | None = None
        self._space: str | None = None

    def _get_client(self) -> chromadb.PersistentClient:
        if self._client is None:
            self._client = chromadb.PersistentClient(
                path=os.path.abspath(self.persist_dir),
                settings=Settings(anonymized_telemetry=False),
            )
        return self._client

    def _get_collection(self):
        if self._collection is None:
            self._collection = self._get_client().get_collection(self.collection_name)
        return self._collection

    def _get_space(self) -> str:
        if self._space is not None:
            return self._space
        metadata = getattr(self._get_collection(), "metadata", None) or {}
        space = str(metadata.get("hnsw:space") or "l2").lower()
        self._space = space
        return space

    def _get_embedder(self) -> SentenceTransformer:
        if self._embedder is None:
            self._embedder = SentenceTransformer(self.embedding_model_name)
        return self._embedder

    def _distance_to_cosine_similarity(self, distance: float | None) -> float | None:
        if distance is None:
            return None

        d = float(distance)
        space = self._get_space()

        # Chroma cosine space returns distance ~= (1 - cosine_similarity)
        if space == "cosine":
            sim = 1.0 - d
        # For normalized vectors, squared L2 distance maps to cosine via:
        # cosine_similarity = 1 - (||u-v||^2)/2
        elif space in {"l2", "euclidean"}:
            sim = 1.0 - ((d * d) / 2.0)
        # Inner-product space already behaves like a similarity-like value.
        elif space in {"ip", "inner_product"}:
            sim = d
        else:
            sim = 1.0 - d

        return max(-1.0, min(1.0, sim))

    def search(self, query: str, top_k: int = 4, where: dict[str, Any] | None = None) -> RAGResult:
        """Query Chroma by embedding similarity, else return a stub fallback."""
        top_k = max(1, min(int(top_k), 10))
        clean_query = (query or "").strip()
        if not clean_query:
            return RAGResult(
                query="",
                top_k=top_k,
                documents=[],
                status="error",
                message="Query must not be empty.",
            )

        try:
            collection = self._get_collection()
            query_embedding = self._get_embedder().encode(
                [clean_query],
                normalize_embeddings=True,
            )[0].tolist()
            result = collection.query(
                query_embeddings=[query_embedding],
                n_results=top_k,
                include=["documents", "metadatas", "distances"],
                where=where or None,
            )

            ids = (result.get("ids") or [[]])[0]
            documents = (result.get("documents") or [[]])[0]
            metadatas = (result.get("metadatas") or [[]])[0]
            distances = (result.get("distances") or [[]])[0]

            hits: list[dict[str, Any]] = []
            for idx, doc_id in enumerate(ids):
                meta = metadatas[idx] if idx < len(metadatas) and metadatas[idx] else {}
                distance = distances[idx] if idx < len(distances) else None
                score = self._distance_to_cosine_similarity(distance)
                hits.append(
                    {
                        "id": doc_id,
                        "source": meta.get("source", "unknown"),
                        "chunk": documents[idx] if idx < len(documents) else "",
                        "score": score,
                        "metadata": meta,
                    }
                )

            return RAGResult(
                query=clean_query,
                top_k=top_k,
                documents=hits,
                status="ok",
                message=(
                    f"Retrieved {len(hits)} chunk(s) from Chroma collection "
                    f"'{self.collection_name}' (space={self._get_space()})."
                ),
            )

        except Exception as exc:
            docs = [
                {
                    "id": "stub-1",
                    "source": "stub",
                    "chunk": (
                        "RAG fallback: Chroma retrieval unavailable. Check CHROMA_PERSIST_DIR, "
                        "CHROMA_COLLECTION, and embedding model configuration."
                    ),
                    "score": 0.0,
                }
            ]
            return RAGResult(
                query=clean_query,
                top_k=top_k,
                documents=docs,
                status="stub",
                message=f"Chroma retrieval unavailable: {exc}",
            )
