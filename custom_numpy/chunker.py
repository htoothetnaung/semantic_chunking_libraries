from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
from scipy.spatial.distance import cosine

from ..base import ChunkerAdapter, make_chunk_id
from ..schemas import ChunkRecord, DocumentRecord


def merge_short_documents(split_texts: list[str], min_len: int) -> list[str]:
    merged: list[str] = []
    for text in split_texts:
        stripped = text.strip()
        if not stripped:
            continue
        if merged and len(stripped) < min_len:
            merged[-1] = f"{merged[-1]} {stripped}"
        else:
            merged.append(stripped)
    return merged


def cosine_distances(embeddings: list[list[float]]) -> list[float]:
    return [
        float(cosine(embeddings[index], embeddings[index - 1]))
        for index in range(1, len(embeddings))
    ]


def get_breakpoints(
    split_texts: list[str],
    split_embeddings: list[list[float]],
    *,
    length_threshold: int,
    percentile_threshold: float,
) -> list[int]:
    """Use the repo's stack-based breakpoint generator with a SciPy fallback."""

    try:
        local_text_chunking = Path(__file__).resolve().parent.parent
        if (local_text_chunking / "text_chunking").exists():
            if str(local_text_chunking) not in sys.path:
                sys.path.insert(0, str(local_text_chunking))
        else:
            package_parent = Path(__file__).resolve().parents[3]
            if str(package_parent) not in sys.path:
                sys.path.insert(0, str(package_parent))
        from text_chunking.splitting.SemanticSplitGenerator import (
            SemanticSplitGenerator,
        )

        generator = SemanticSplitGenerator(
            llm_chain=None,
            split_texts=split_texts,
            split_text_embeddings=split_embeddings,
        )
        breakpoints = generator.build_chunks_stack(
            length_threshold=length_threshold,
            cosine_distance_percentile_threshold=percentile_threshold,
        )
        return sorted(int(index) for index in breakpoints)
    except Exception:
        if len(split_embeddings) <= 1:
            return []
        distances = cosine_distances(split_embeddings)
        threshold = np.percentile(distances, 100 * percentile_threshold)
        candidates = [
            index for index, distance in enumerate(distances) if distance >= threshold
        ]
        breakpoints: list[int] = []
        start = 0
        for index in candidates:
            group_len = sum(len(text) for text in split_texts[start : index + 1])
            if group_len >= length_threshold:
                breakpoints.append(index)
                start = index + 1
        return breakpoints


def build_semantic_groups(split_texts: list[str], breakpoints: list[int]) -> list[str]:
    groups: list[str] = []
    start = 0
    for breakpoint in [*breakpoints, len(split_texts) - 1]:
        group = " ".join(split_texts[start : breakpoint + 1]).strip()
        if group:
            groups.append(group)
        start = breakpoint + 1
    return groups


class CustomScipySemanticAdapter(ChunkerAdapter):
    """Repo-native SciPy semantic breakpoint adapter.

    The class name is kept for CLI compatibility with the earlier benchmark,
    but this now mirrors backend.app.services.chunking and
    notebooks/02_multi_document_semantic_chunking.ipynb.
    """

    def __init__(
        self,
        *,
        embeddings: object,
        chunk_size: int = 800,
        chunk_overlap: int = 80,
        min_chunk_len: int = 150,
        percentile_threshold: float = 0.80,
        length_threshold: int = 2500,
        method_name: str = "custom_scipy_recursive_semantic_800_80_p80_len2500",
    ) -> None:
        self.embeddings = embeddings
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self.min_chunk_len = min_chunk_len
        self.percentile_threshold = percentile_threshold
        self.length_threshold = length_threshold
        self.method_name = method_name

    def chunk_documents(self, documents: list[DocumentRecord]) -> list[ChunkRecord]:
        try:
            from langchain_text_splitters import RecursiveCharacterTextSplitter
        except ImportError as exc:
            raise ImportError(
                "Custom SciPy semantic adapter requires langchain-text-splitters."
            ) from exc

        splitter = RecursiveCharacterTextSplitter(
            chunk_size=self.chunk_size,
            chunk_overlap=self.chunk_overlap,
            separators=["\n\n", "\n", ".", " ", ""],
            is_separator_regex=False,
        )

        rows: list[ChunkRecord] = []
        for doc in documents:
            split_texts = merge_short_documents(
                splitter.split_text(doc.text),
                self.min_chunk_len,
            )
            split_embeddings = self.embeddings.embed_documents(split_texts)
            breakpoints = get_breakpoints(
                split_texts,
                split_embeddings,
                length_threshold=self.length_threshold,
                percentile_threshold=self.percentile_threshold,
            )
            semantic_groups = build_semantic_groups(split_texts, breakpoints)
            for idx, text in enumerate(semantic_groups, start=1):
                rows.append(
                    ChunkRecord(
                        method=self.method_name,
                        doc_id=doc.doc_id,
                        chunk_id=make_chunk_id(doc.doc_id, idx),
                        text=text,
                        metadata={
                            "base_split_count": len(split_texts),
                            "breakpoints": breakpoints,
                            "cosine_distances": cosine_distances(split_embeddings)
                            if len(split_embeddings) > 1
                            else [],
                            "chunk_size": self.chunk_size,
                            "chunk_overlap": self.chunk_overlap,
                            "min_chunk_len": self.min_chunk_len,
                            "percentile_threshold": self.percentile_threshold,
                            "length_threshold": self.length_threshold,
                        },
                    )
                )
        return rows


NumpySentenceWindowAdapter = CustomScipySemanticAdapter
