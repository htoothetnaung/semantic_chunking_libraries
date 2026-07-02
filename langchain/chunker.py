from __future__ import annotations

from dataclasses import dataclass

from ..base import ChunkerAdapter, make_chunk_id
from ..schemas import ChunkRecord, DocumentRecord


@dataclass(frozen=True)
class LangChainMethod:
    method_name: str
    kind: str
    chunk_size: int = 800
    chunk_overlap: int = 80
    breakpoint_threshold_type: str = "percentile"
    breakpoint_threshold_amount: float | None = 95
    min_chunk_chars: int = 150


class LangChainAdapter(ChunkerAdapter):
    def __init__(
        self,
        *,
        embeddings: object,
        method: LangChainMethod,
    ) -> None:
        self.embeddings = embeddings
        self.method = method

    def chunk_documents(self, documents: list[DocumentRecord]) -> list[ChunkRecord]:
        try:
            from langchain_core.documents import Document
            from langchain_text_splitters import RecursiveCharacterTextSplitter
            from langchain_experimental.text_splitter import SemanticChunker
        except ImportError as exc:
            raise ImportError(
                "LangChainAdapter requires langchain-core, langchain-text-splitters, "
                "and langchain-experimental."
            ) from exc

        if self.method.kind == "recursive":
            splitter = RecursiveCharacterTextSplitter(
                chunk_size=self.method.chunk_size,
                chunk_overlap=self.method.chunk_overlap,
                separators=["\n\n", "\n", ". ", " ", ""],
                add_start_index=False,
            )
        elif self.method.kind == "semantic":
            splitter = SemanticChunker(
                embeddings=self.embeddings,
                buffer_size=1,
                breakpoint_threshold_type=self.method.breakpoint_threshold_type,
                breakpoint_threshold_amount=self.method.breakpoint_threshold_amount,
                sentence_split_regex=r"(?<=[.?!])\s+",
            )
        else:
            raise ValueError(f"Unsupported LangChain method kind '{self.method.kind}'.")

        rows: list[ChunkRecord] = []
        for doc in documents:
            lc_doc = Document(
                page_content=doc.text,
                metadata={"doc_id": doc.doc_id, "pdf_filename": doc.pdf_filename},
            )
            for idx, chunk in enumerate(splitter.split_documents([lc_doc]), start=1):
                text = chunk.page_content.strip()
                if len(text) < self.method.min_chunk_chars:
                    continue
                rows.append(
                    ChunkRecord(
                        method=self.method.method_name,
                        doc_id=doc.doc_id,
                        chunk_id=make_chunk_id(doc.doc_id, idx),
                        text=text,
                        metadata={
                            "framework": "langchain",
                            "kind": self.method.kind,
                            "chunk_size": self.method.chunk_size,
                            "chunk_overlap": self.method.chunk_overlap,
                            "breakpoint_threshold_type": self.method.breakpoint_threshold_type,
                            "breakpoint_threshold_amount": self.method.breakpoint_threshold_amount,
                        },
                    )
                )
        return rows


class LangChainSemanticAdapter(LangChainAdapter):
    def __init__(
        self,
        *,
        embeddings: object,
        breakpoint_threshold_type: str = "percentile",
        breakpoint_threshold_amount: float | None = 95,
        method_name: str = "langchain_semantic_percentile_95",
        min_chunk_chars: int = 150,
    ) -> None:
        super().__init__(
            embeddings=embeddings,
            method=LangChainMethod(
                method_name=method_name,
                kind="semantic",
                breakpoint_threshold_type=breakpoint_threshold_type,
                breakpoint_threshold_amount=breakpoint_threshold_amount,
                min_chunk_chars=min_chunk_chars,
            ),
        )


def build_langchain_adapters(embeddings: object) -> list[ChunkerAdapter]:
    methods = [
        LangChainMethod(
            method_name="langchain_recursive_800_80",
            kind="recursive",
            chunk_size=800,
            chunk_overlap=80,
        ),
        LangChainMethod(
            method_name="langchain_semantic_percentile_90",
            kind="semantic",
            breakpoint_threshold_type="percentile",
            breakpoint_threshold_amount=90,
        ),
        LangChainMethod(
            method_name="langchain_semantic_percentile_95",
            kind="semantic",
            breakpoint_threshold_type="percentile",
            breakpoint_threshold_amount=95,
        ),
        LangChainMethod(
            method_name="langchain_semantic_gradient_95",
            kind="semantic",
            breakpoint_threshold_type="gradient",
            breakpoint_threshold_amount=95,
        ),
    ]
    return [LangChainAdapter(embeddings=embeddings, method=method) for method in methods]
