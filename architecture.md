# Standalone Adapters Package Architecture

This document provides a detailed explanation of what each file and folder does within the standalone `adapters` package.

---

## Core System Files

### [base.py](file:///c:/Users/austin/Documents/Brillar_job/genai/semantic_chunking/adapters/base.py)
Declares the baseline interface for all chunking adapters:
- **`ChunkerAdapter` (ABC)**: Abstract base class requiring subclasses to implement `chunk_documents`.
- **`make_chunk_id`**: Standardizes chunk naming conventions (`{doc_id}::chunk_{index:04d}`).

### [schemas.py](file:///c:/Users/austin/Documents/Brillar_job/genai/semantic_chunking/adapters/schemas.py)
Contains the decoupled data models:
- **`DocumentRecord`**: Represents the input document with `doc_id`, `pdf_filename`, and `text`.
- **`ChunkRecord`**: Represents output chunks with attributes like `method`, `chunk_id`, `text`, character spans (`start_char`, `end_char`), and detailed run-time `metadata`.

---

## Chunking Adapters

### [fixed/chunker.py](file:///c:/Users/austin/Documents/Brillar_job/genai/semantic_chunking/adapters/fixed/chunker.py)
Contains the **`FixedWindowAdapter`**:
- A dependency-light character-count baseline splitter.
- Splits text into fixed size character blocks with a sliding window (specified overlap). Very fast and zero network/ML dependency.

### [semchunk/chunker.py](file:///c:/Users/austin/Documents/Brillar_job/genai/semantic_chunking/adapters/semchunk/chunker.py)
Contains the **`SemchunkAdapter`**:
- Wraps the `semchunk` library.
- Splits text recursively at structural boundaries (newlines, tabs, spaces, punctuation) and merges them using binary search to fit within precise token counts.

### [langchain/chunker.py](file:///c:/Users/austin/Documents/Brillar_job/genai/semantic_chunking/adapters/langchain/chunker.py)
Contains the **`LangChainAdapter`** and **`LangChainSemanticAdapter`**:
- **`LangChainAdapter`**: Implements Recursive Character (splits by descending delimiter priority: `\n\n`, `\n`, `. `, ` `, `""`) and Semantic (splits at percentile/gradient semantic distance thresholds) splitting using the `langchain-text-splitters` and `langchain-experimental` APIs.

### [llamaindex/chunker.py](file:///c:/Users/austin/Documents/Brillar_job/genai/semantic_chunking/adapters/llamaindex/chunker.py)
Contains the **`LlamaIndexAdapter`** and **`LlamaIndexSemanticAdapter`**:
- Wraps LlamaIndex's `SentenceSplitter` (token/sentence-boundary splitting) and `SemanticSplitterNodeParser` (splits based on embedding similarity threshold).

### [aurelio/chunker.py](file:///c:/Users/austin/Documents/Brillar_job/genai/semantic_chunking/adapters/aurelio/chunker.py)
Contains adapters for Aurelio AI's `semantic-chunkers`:
- **`AurelioStatisticalAdapter`**: Splits based on sliding-window statistical changes in sentence embedding similarity.
- **`AurelioConsecutiveAdapter`**: Splits based on raw similarity drops between consecutive sentences.
- **`AurelioCumulativeAdapter`**: Splits based on similarity drops between the cumulative text of the current block and the next sentence.

### [semantic_router/chunker.py](file:///c:/Users/austin/Documents/Brillar_job/genai/semantic_chunking/adapters/semantic_router/chunker.py)
Contains the **`SemanticRouterAdapter`**:
- Wrapper adapter supporting semantic-router/Aurelio style chunkers.

### [custom_numpy/chunker.py](file:///c:/Users/austin/Documents/Brillar_job/genai/semantic_chunking/adapters/custom_numpy/chunker.py)
Contains the **`CustomScipySemanticAdapter`**:
- In-house semantic splitter.
- Uses `RecursiveCharacterTextSplitter` for sentence/paragraph splits, embeds them, and uses SciPy (`cosine` distance) and NumPy percentile calculations to find breakpoints recursively using a stack-based algorithm.

---

## Embedded Library Dependencies

To ensure 100% self-containment, these local libraries have been cloned directly inside the package:

- **`text_chunking/`**: In-house text splitting module. Contains the stack-based semantic splitter (`splitting/SemanticSplitGenerator.py`).
- **`semantic_chunkers/`**: Cloned Aurelio AI semantic-chunkers library implementing Consecutive, Cumulative, and Statistical chunkers.
- **`semchunk_lib/`**: Cloned `semchunk` library implementing recursively merged token-based splitting.

---

## JavaScript Port

### `js_conversion/`
Provides complete, production-ready Node.js translations of the Python codebase:
- **`schemas.js` / `base.js`**: Replicates python schemas and ID generators.
- **`fixed_chunker.js`**: Zero-dependency character-sliding window port.
- **`semchunk_chunker.js`**: Self-contained token-based recursive merging chunker.
- **`langchain_chunker.js`**: Custom zero-dependency recursive character text splitter and semantic chunker ports.
- **`llamaindex_chunker.js`**: LlamaIndex equivalent Javascript patterns.
- **`aurelio_chunker.js`**: Zero-dependency consecutive/cumulative semantic similarity ports.
- **`custom_numpy_chunker.js`**: Port of the stack-based `SemanticSplitGenerator` and `CustomScipySemanticAdapter` utilizing JS-native cosine calculations.
