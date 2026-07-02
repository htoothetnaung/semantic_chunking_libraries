# Self-Contained Chunker Adapters

This package contains decoupled adapters for various semantic and structural text chunking libraries. It is designed to be fully self-contained and ready to send to development teams.

---

## Folder Structure

- **`aurelio/`**: Statistical, Consecutive, and Cumulative adapters.
- **`custom_numpy/`**: SciPy stack-based semantic splitter adapter.
- **`fixed/`**: Baseline character sliding-window adapter.
- **`langchain/`**: LangChain recursive and semantic adapters.
- **`llamaindex/`**: LlamaIndex sentence and semantic adapters.
- **`semantic_router/`**: Semantic router wrapping adapter.
- **`semchunk/`**: Wrapper adapter for semchunk.
- **`text_chunking/`**, **`semantic_chunkers/`**, **`semchunk_lib/`**: Cloned library dependencies for 100% self-containment.
- **`js_conversion/`**: Node.js ES6 ports of all adapters.
- **`architecture.md`**: Architectural breakdown of every file, class, and method.
- **`benchmarks.md`**: Comprehensive benchmark results evaluated on credit rating rationales (BGE vs Gemini).

---

## Python Setup and Usage

All adapters implement the baseline `ChunkerAdapter` interface in `base.py`:
- `def chunk_documents(self, documents: list[DocumentRecord]) -> list[ChunkRecord]:`

### Running the Python code:
```python
from adapters.schemas import DocumentRecord
from adapters.fixed.chunker import FixedWindowAdapter

doc = DocumentRecord(
    doc_id="doc_1", 
    pdf_filename="report.pdf", 
    text="Some long document text..."
)

adapter = FixedWindowAdapter(chunk_chars=1000, overlap_chars=100)
chunks = adapter.chunk_documents([doc])

for chunk in chunks:
    print(f"Chunk ID: {chunk.chunk_id} | Text: {chunk.text}")
```

---

## JavaScript/Node.js Setup and Usage

Zero-dependency ports are available under `js_conversion/` and work in standard Node.js environments.

### Running the JavaScript code:
```javascript
const { DocumentRecord } = require('./js_conversion/schemas');
const { FixedWindowAdapter } = require('./js_conversion/fixed_chunker');

const doc = new DocumentRecord(
  "doc_1", 
  "report.pdf", 
  "Some long document text..."
);

const adapter = new FixedWindowAdapter(1000, 100);
const chunks = adapter.chunkDocuments([doc]);

for (const chunk of chunks) {
  console.log(`Chunk ID: ${chunk.chunkId} | Text: ${chunk.text}`);
}
```

For semantic splitting, provide an async embeddings function matching the provider's API:
```javascript
const { LangChainSemanticAdapter } = require('./js_conversion/langchain_chunker');

// Mock embeddings function (replace with OpenAI or Gemini API)
const embedder = async (texts) => {
  return texts.map(() => Array(1536).fill(0).map(() => Math.random()));
};

const semanticAdapter = new LangChainSemanticAdapter(embedder, 'percentile', 90);
semanticAdapter.chunkDocuments([doc]).then(chunks => {
  console.log(`Generated ${chunks.length} semantic chunks.`);
});
```
