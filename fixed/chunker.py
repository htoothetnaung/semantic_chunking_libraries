from __future__ import annotations

from ..base import ChunkerAdapter, make_chunk_id
from ..schemas import ChunkRecord, DocumentRecord


class FixedWindowAdapter(ChunkerAdapter):
    """Dependency-light baseline used for smoke tests and sanity comparisons."""

    def __init__(
        self,
        *,
        chunk_chars: int = 3200,
        overlap_chars: int = 320,
        method_name: str = "fixed_window_chars_3200_320",
    ) -> None:
        if chunk_chars <= 0:
            raise ValueError("chunk_chars must be positive")
        if overlap_chars < 0 or overlap_chars >= chunk_chars:
            raise ValueError("overlap_chars must be >= 0 and smaller than chunk_chars")
        self.chunk_chars = chunk_chars
        self.overlap_chars = overlap_chars
        self.method_name = method_name

    def chunk_documents(self, documents: list[DocumentRecord]) -> list[ChunkRecord]:
        chunks: list[ChunkRecord] = []
        step = self.chunk_chars - self.overlap_chars

        for doc in documents:
            index = 1
            for start in range(0, len(doc.text), step):
                end = min(start + self.chunk_chars, len(doc.text))
                text = doc.text[start:end].strip()
                if text:
                    chunks.append(
                        ChunkRecord(
                            method=self.method_name,
                            doc_id=doc.doc_id,
                            chunk_id=make_chunk_id(doc.doc_id, index),
                            text=text,
                            start_char=start,
                            end_char=end,
                        )
                    )
                    index += 1
                if end >= len(doc.text):
                    break
        return chunks

