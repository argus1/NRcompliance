"""Ingest a PDF into ChromaDB using Docling intelligent chunking.

Usage:
  /Users/argussun/Documents/NRcompliance/.venv/bin/python ingest_pdf_docling_chroma.py \
    --pdf ../my-file.pdf \
    --persist-dir ./chroma_db \
    --collection nsir_standards
"""

from __future__ import annotations

import argparse
import hashlib
import os
from typing import Iterable, List

import chromadb
from chromadb.config import Settings
from docling.document_converter import DocumentConverter
from sentence_transformers import SentenceTransformer


def _load_chunker():
    """Load the best available Docling chunker implementation."""
    try:
        from docling.chunking import HybridChunker

        return HybridChunker()
    except Exception:
        pass

    try:
        from docling.chunking import HierarchicalChunker

        return HierarchicalChunker()
    except Exception as exc:
        raise RuntimeError(
            "No supported Docling chunker found. Ensure docling is installed from pip wheel "
            "with chunking modules available."
        ) from exc


def _chunk_document(pdf_path: str) -> List[str]:
    converter = DocumentConverter()
    result = converter.convert(pdf_path)

    # Docling result object may expose the document under one of these names.
    doc = getattr(result, "document", None) or getattr(result, "doc", None)
    if doc is None:
        raise RuntimeError("Docling conversion did not return a document object")

    chunker = _load_chunker()

    # Different docling releases expose either chunk() or split().
    if hasattr(chunker, "chunk"):
        raw_chunks: Iterable = chunker.chunk(doc)
    elif hasattr(chunker, "split"):
        raw_chunks = chunker.split(doc)
    else:
        raise RuntimeError("Docling chunker has neither chunk() nor split()")

    chunks: List[str] = []
    for c in raw_chunks:
        text = getattr(c, "text", None)
        if text is None:
            text = str(c)
        text = text.strip()
        if text:
            chunks.append(text)

    if not chunks:
        raise RuntimeError("Docling returned zero chunks for this PDF")

    return chunks


def _build_ids(source_pdf: str, chunks: List[str]) -> List[str]:
    ids = []
    base = os.path.basename(source_pdf)
    for idx, chunk in enumerate(chunks):
        digest = hashlib.sha1(chunk.encode("utf-8")).hexdigest()[:12]
        ids.append(f"{base}-{idx:05d}-{digest}")
    return ids


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--pdf", required=True, help="Path to source PDF")
    parser.add_argument("--persist-dir", default="./chroma_db", help="Chroma persistence directory")
    parser.add_argument("--collection", default="nsir_standards", help="Chroma collection name")
    parser.add_argument(
        "--embedding-model",
        default="sentence-transformers/all-MiniLM-L6-v2",
        help="SentenceTransformer model name",
    )
    args = parser.parse_args()

    pdf_path = os.path.abspath(args.pdf)
    if not os.path.exists(pdf_path):
        raise FileNotFoundError(f"PDF not found: {pdf_path}")

    chunks = _chunk_document(pdf_path)
    ids = _build_ids(pdf_path, chunks)

    embedder = SentenceTransformer(args.embedding_model)
    embeddings = embedder.encode(chunks, normalize_embeddings=True).tolist()

    client = chromadb.PersistentClient(
        path=os.path.abspath(args.persist_dir),
        settings=Settings(anonymized_telemetry=False),
    )
    collection = client.get_or_create_collection(name=args.collection)

    source_name = os.path.basename(pdf_path)
    metadatas = [
        {
            "source": source_name,
            "chunk_index": idx,
            "embedding_model": args.embedding_model,
            "chunker": "docling-intelligent",
        }
        for idx, _ in enumerate(chunks)
    ]

    collection.upsert(ids=ids, documents=chunks, embeddings=embeddings, metadatas=metadatas)

    print(f"Ingested {len(chunks)} chunks into collection '{args.collection}'")
    print(f"Persist dir: {os.path.abspath(args.persist_dir)}")


if __name__ == "__main__":
    main()
