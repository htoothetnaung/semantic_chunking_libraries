from __future__ import annotations

from typing import Any

import sys
from pathlib import Path

# Add local path for self-containment
local_semantic_chunkers = Path(__file__).resolve().parent.parent
if (local_semantic_chunkers / "semantic_chunkers").exists() and str(local_semantic_chunkers) not in sys.path:
    sys.path.insert(0, str(local_semantic_chunkers))

from ..base import ChunkerAdapter, make_chunk_id
from ..schemas import ChunkRecord, DocumentRecord


def _chunk_text(chunk: Any) -> str:
    return getattr(chunk, "content", str(chunk)).strip()


def _chunk_metadata(chunk: Any, *, chunker_name: str) -> dict[str, Any]:
    return {
        "framework": "semantic_chunkers",
        "chunker": chunker_name,
        "triggered_score": getattr(chunk, "triggered_score", None),
        "is_triggered": getattr(chunk, "is_triggered", None),
        "token_count": getattr(chunk, "token_count", None),
    }


class AurelioBaseAdapter(ChunkerAdapter):
    def __init__(
        self,
        *,
        encoder: object,
        method_name: str,
        min_chunk_chars: int = 150,
    ) -> None:
        self.encoder = encoder
        self.method_name = method_name
        self.min_chunk_chars = min_chunk_chars

    def _build_chunker(self):
        raise NotImplementedError

    @property
    def chunker_name(self) -> str:
        return self.__class__.__name__

    def chunk_documents(self, documents: list[DocumentRecord]) -> list[ChunkRecord]:
        chunker = self._build_chunker()

        rows: list[ChunkRecord] = []
        for doc in documents:
            for idx, chunk in enumerate(chunker([doc.text])[0], start=1):
                text = _chunk_text(chunk)
                if len(text) < self.min_chunk_chars:
                    continue
                rows.append(
                    ChunkRecord(
                        method=self.method_name,
                        doc_id=doc.doc_id,
                        chunk_id=make_chunk_id(doc.doc_id, idx),
                        text=text,
                        metadata=_chunk_metadata(chunk, chunker_name=self.chunker_name),
                    )
                )
        return rows


class AurelioStatisticalAdapter(AurelioBaseAdapter):
    def __init__(
        self,
        *,
        encoder: object,
        min_split_tokens: int = 120,
        max_split_tokens: int = 420,
        window_size: int = 5,
        method_name: str = "aurelio_statistical_bge_small",
        min_chunk_chars: int = 150,
    ) -> None:
        super().__init__(
            encoder=encoder,
            method_name=method_name,
            min_chunk_chars=min_chunk_chars,
        )
        self.min_split_tokens = min_split_tokens
        self.max_split_tokens = max_split_tokens
        self.window_size = window_size

    @property
    def chunker_name(self) -> str:
        return "statistical"

    def _build_chunker(self):
        try:
            from semantic_chunkers import StatisticalChunker
        except ImportError as exc:
            raise ImportError(
                "AurelioStatisticalAdapter requires the local semantic_chunkers package."
            ) from exc

        return StatisticalChunker(
            encoder=self.encoder,
            min_split_tokens=self.min_split_tokens,
            max_split_tokens=self.max_split_tokens,
            window_size=self.window_size,
            plot_chunks=False,
            enable_statistics=False,
        )


class AurelioConsecutiveAdapter(AurelioBaseAdapter):
    def __init__(
        self,
        *,
        encoder: object,
        score_threshold: float = 0.3,
        method_name: str = "aurelio_consecutive_bge_small_t030",
        min_chunk_chars: int = 150,
    ) -> None:
        super().__init__(
            encoder=encoder,
            method_name=method_name,
            min_chunk_chars=min_chunk_chars,
        )
        self.score_threshold = score_threshold

    @property
    def chunker_name(self) -> str:
        return "consecutive"

    def _build_chunker(self):
        try:
            from semantic_chunkers import ConsecutiveChunker
        except ImportError as exc:
            raise ImportError(
                "AurelioConsecutiveAdapter requires the local semantic_chunkers package."
            ) from exc

        return ConsecutiveChunker(
            encoder=self.encoder,
            score_threshold=self.score_threshold,
        )


class AurelioCumulativeAdapter(AurelioBaseAdapter):
    def __init__(
        self,
        *,
        encoder: object,
        score_threshold: float = 0.3,
        method_name: str = "aurelio_cumulative_bge_small_t030",
        min_chunk_chars: int = 150,
    ) -> None:
        super().__init__(
            encoder=encoder,
            method_name=method_name,
            min_chunk_chars=min_chunk_chars,
        )
        self.score_threshold = score_threshold

    @property
    def chunker_name(self) -> str:
        return "cumulative"

    def _build_chunker(self):
        try:
            from semantic_chunkers import CumulativeChunker
        except ImportError as exc:
            raise ImportError(
                "AurelioCumulativeAdapter requires the local semantic_chunkers package."
            ) from exc

        return CumulativeChunker(
            encoder=self.encoder,
            score_threshold=self.score_threshold,
        )
