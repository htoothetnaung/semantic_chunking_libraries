from __future__ import annotations

import re
import sys
from pathlib import Path
from typing import Callable

from ..base import ChunkerAdapter, make_chunk_id
from ..schemas import ChunkRecord, DocumentRecord


class SemchunkAdapter(ChunkerAdapter):
    def __init__(
        self,
        *,
        tokenizer_or_token_counter: str | Callable[[str], int] = "cl100k_base",
        chunk_size: int = 800,
        overlap: int | float | None = 80,
        method_name: str = "semchunk_cl100k_800_overlap_80",
        local_src: str | Path | None = None,
        min_chunk_chars: int = 150,
    ) -> None:
        self.tokenizer_or_token_counter = tokenizer_or_token_counter
        self.chunk_size = chunk_size
        self.overlap = overlap
        self.method_name = method_name
        self.local_src = Path(local_src) if local_src is not None else None
        self.min_chunk_chars = min_chunk_chars

    def _import_semchunk(self):
        local_semchunk = Path(__file__).resolve().parent.parent / "semchunk_lib"
        if local_semchunk.exists():
            if str(local_semchunk.parent) not in sys.path:
                sys.path.insert(0, str(local_semchunk.parent))
            try:
                import semchunk_lib as semchunk
                return semchunk
            except ImportError:
                pass

        if self.local_src is not None and str(self.local_src) not in sys.path:
            sys.path.insert(0, str(self.local_src))
        try:
            import semchunk
        except ImportError as exc:
            raise ImportError(
                "SemchunkAdapter requires the local semchunk package and its "
                f"runtime dependencies. Original import error: {exc}"
            ) from exc
        return semchunk

    def chunk_documents(self, documents: list[DocumentRecord]) -> list[ChunkRecord]:
        semchunk = self._import_semchunk()
        chunker = semchunk.chunkerify(
            self.tokenizer_or_token_counter,
            self.chunk_size,
        )

        rows: list[ChunkRecord] = []
        for doc in documents:
            chunks = chunker(doc.text, overlap=self.overlap)
            for idx, text in enumerate(chunks, start=1):
                text = text.strip()
                if len(text) < self.min_chunk_chars:
                    continue
                rows.append(
                    ChunkRecord(
                        method=self.method_name,
                        doc_id=doc.doc_id,
                        chunk_id=make_chunk_id(doc.doc_id, idx),
                        text=text,
                        metadata={
                            "chunk_size": self.chunk_size,
                            "overlap": self.overlap,
                            "token_counter": (
                                self.tokenizer_or_token_counter
                                if isinstance(self.tokenizer_or_token_counter, str)
                                else getattr(
                                    self.tokenizer_or_token_counter,
                                    "__name__",
                                    "callable",
                                )
                            ),
                        },
                    )
                )
        return rows


def word_token_count(text: str) -> int:
    return len(re.findall(r"\S+", text))


def build_semchunk_adapters(local_src: str | Path | None = None) -> list[ChunkerAdapter]:
    return [
        SemchunkAdapter(
            tokenizer_or_token_counter="cl100k_base",
            chunk_size=800,
            overlap=None,
            method_name="semchunk_cl100k_800",
            local_src=local_src,
        ),
        SemchunkAdapter(
            tokenizer_or_token_counter="cl100k_base",
            chunk_size=800,
            overlap=80,
            method_name="semchunk_cl100k_800_overlap_80",
            local_src=local_src,
        ),
        SemchunkAdapter(
            tokenizer_or_token_counter="cl100k_base",
            chunk_size=1200,
            overlap=120,
            method_name="semchunk_cl100k_1200_overlap_120",
            local_src=local_src,
        ),
        SemchunkAdapter(
            tokenizer_or_token_counter=word_token_count,
            chunk_size=300,
            overlap=30,
            method_name="semchunk_wordcount_300_overlap_30",
            local_src=local_src,
        ),
    ]
