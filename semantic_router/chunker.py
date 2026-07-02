from __future__ import annotations

from ..base import ChunkerAdapter, make_chunk_id
from ..schemas import ChunkRecord, DocumentRecord


class SemanticRouterAdapter(ChunkerAdapter):
    """Adapter for local semantic_chunkers/semantic-router style chunkers."""

    def __init__(self, *, chunker: object, method_name: str) -> None:
        self.chunker = chunker
        self.method_name = method_name

    def chunk_documents(self, documents: list[DocumentRecord]) -> list[ChunkRecord]:
        rows: list[ChunkRecord] = []
        for doc in documents:
            chunk_groups = self.chunker([doc.text])
            if not chunk_groups:
                continue
            for idx, chunk in enumerate(chunk_groups[0], start=1):
                text = getattr(chunk, "content", str(chunk)).strip()
                if not text:
                    continue
                rows.append(
                    ChunkRecord(
                        method=self.method_name,
                        doc_id=doc.doc_id,
                        chunk_id=make_chunk_id(doc.doc_id, idx),
                        text=text,
                        metadata={
                            "triggered_score": getattr(chunk, "triggered_score", None),
                            "is_triggered": getattr(chunk, "is_triggered", None),
                        },
                    )
                )
        return rows

