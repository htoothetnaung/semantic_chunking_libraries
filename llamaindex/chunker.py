from __future__ import annotations

from dataclasses import dataclass

from ..base import ChunkerAdapter, make_chunk_id
from ..schemas import ChunkRecord, DocumentRecord


@dataclass(frozen=True)
class LlamaIndexMethod:
    method_name: str
    kind: str
    chunk_size: int = 800
    chunk_overlap: int = 80
    breakpoint_percentile_threshold: int = 95
    buffer_size: int = 1
    min_chunk_chars: int = 150


class LlamaIndexAdapter(ChunkerAdapter):
    def __init__(
        self,
        *,
        embed_model: object,
        method: LlamaIndexMethod,
    ) -> None:
        self.embed_model = embed_model
        self.method = method

    def chunk_documents(self, documents: list[DocumentRecord]) -> list[ChunkRecord]:
        try:
            from llama_index.core import Document
            from llama_index.core.node_parser import (
                SemanticSplitterNodeParser,
                SentenceSplitter,
            )
        except ImportError as exc:
            raise ImportError(
                "LlamaIndexAdapter requires llama-index."
            ) from exc

        if self.method.kind == "sentence":
            parser = SentenceSplitter(
                chunk_size=self.method.chunk_size,
                chunk_overlap=self.method.chunk_overlap,
            )
        elif self.method.kind == "semantic":
            parser = SemanticSplitterNodeParser(
                embed_model=self.embed_model,
                breakpoint_percentile_threshold=self.method.breakpoint_percentile_threshold,
                buffer_size=self.method.buffer_size,
            )
        else:
            raise ValueError(f"Unsupported LlamaIndex method kind '{self.method.kind}'.")

        rows: list[ChunkRecord] = []
        for doc in documents:
            li_doc = Document(
                text=doc.text,
                metadata={"doc_id": doc.doc_id, "pdf_filename": doc.pdf_filename},
            )
            for idx, node in enumerate(parser.get_nodes_from_documents([li_doc]), start=1):
                text = node.get_content().strip()
                if len(text) < self.method.min_chunk_chars:
                    continue
                rows.append(
                    ChunkRecord(
                        method=self.method.method_name,
                        doc_id=doc.doc_id,
                        chunk_id=make_chunk_id(doc.doc_id, idx),
                        text=text,
                        metadata={
                            "framework": "llamaindex",
                            "kind": self.method.kind,
                            "node_id": node.node_id,
                            "chunk_size": self.method.chunk_size,
                            "chunk_overlap": self.method.chunk_overlap,
                            "breakpoint_percentile_threshold": (
                                self.method.breakpoint_percentile_threshold
                            ),
                        },
                    )
                )
        return rows


class LlamaIndexSemanticAdapter(LlamaIndexAdapter):
    def __init__(
        self,
        *,
        embed_model: object,
        breakpoint_percentile_threshold: int = 95,
        buffer_size: int = 1,
        method_name: str = "llamaindex_semantic_p95",
        min_chunk_chars: int = 150,
    ) -> None:
        super().__init__(
            embed_model=embed_model,
            method=LlamaIndexMethod(
                method_name=method_name,
                kind="semantic",
                breakpoint_percentile_threshold=breakpoint_percentile_threshold,
                buffer_size=buffer_size,
                min_chunk_chars=min_chunk_chars,
            ),
        )


def build_llamaindex_adapters(embed_model: object) -> list[ChunkerAdapter]:
    methods = [
        LlamaIndexMethod(
            method_name="llamaindex_sentence_800_80",
            kind="sentence",
            chunk_size=800,
            chunk_overlap=80,
        ),
        LlamaIndexMethod(
            method_name="llamaindex_semantic_p90",
            kind="semantic",
            breakpoint_percentile_threshold=90,
        ),
        LlamaIndexMethod(
            method_name="llamaindex_semantic_p95",
            kind="semantic",
            breakpoint_percentile_threshold=95,
        ),
        LlamaIndexMethod(
            method_name="llamaindex_semantic_p98",
            kind="semantic",
            breakpoint_percentile_threshold=98,
        ),
    ]
    return [LlamaIndexAdapter(embed_model=embed_model, method=method) for method in methods]
