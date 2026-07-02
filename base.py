from __future__ import annotations

from abc import ABC, abstractmethod

from .schemas import ChunkRecord, DocumentRecord


class ChunkerAdapter(ABC):
    method_name: str

    @abstractmethod
    def chunk_documents(self, documents: list[DocumentRecord]) -> list[ChunkRecord]:
        raise NotImplementedError


def make_chunk_id(doc_id: str, index: int) -> str:
    return f"{doc_id}::chunk_{index:04d}"

