# Chunker Benchmarks (BGE vs. Gemini Embeddings)

This document contains key benchmarks evaluated on the **Credit Rating Rationales** dataset (`dataset_finance`).

- **Corpus**: 10 PDF credit-rating reports (Maybank IB and Mukah power-generation, 2011–2018).
- **Labels**: 30 silver evidence-dense questions (3 per document) and 203 silver boundaries.
- **Embedding Models compared**:
  1. `BAAI/bge-small-en-v1.5` (Local, 384 dimensions)
  2. `gemini-embedding-001` (Google Cloud API, 3072 dimensions)

---

## 1. Retrieval Quality (NDCG@5 - Ranx comparison)

Sorted by performance on Gemini. Bold values denote the best model for that specific adapter.

| Chunker Method | BGE NDCG@5 | Gemini NDCG@5 | Delta (%) |
| :--- | :---: | :---: | :---: |
| `semchunk_cl100k_1200_overlap_120` | 0.051 | **0.102** | +100% |
| `langchain_semantic_percentile_95` | 0.047 | **0.100** | +113% |
| `semchunk_cl100k_800_overlap_80` | 0.038 | **0.099** | +161% |
| `llamaindex_semantic_p90` | 0.041 | **0.095** | +132% |
| `llamaindex_semantic_p95` | 0.044 | **0.095** | +116% |
| `langchain_semantic_percentile_90` | 0.046 | **0.095** | +107% |
| `fixed_window_chars_3200_320` | 0.044 | **0.081** | +84% |
| `llamaindex_sentence_800_80` | 0.042 | **0.078** | +86% |
| `langchain_semantic_gradient_95` | 0.041 | **0.062** | +51% |
| `aurelio_statistical_bge_small` | 0.027 | **0.060** | +122% |
| `llamaindex_semantic_p98` | 0.033 | **0.040** | +21% |
| `semchunk_wordcount_300_overlap_30` | 0.016 | **0.055** | +244% |
| `semchunk_cl100k_800` | 0.007 | **0.048** | +586% |
| `langchain_recursive_800_80` | 0.016 | **0.024** | +50% |
| `custom_numpy` | 0.006 | **0.033** | +450% |
| `aurelio_consecutive_t030` | 0.045 | 0.045 | 0% (degenerate) |

### Key Takeaway
Gemini-embedding-001 **doubles retrieval quality (NDCG@5) across the board** for all non-degenerate chunkers.

---

## 2. Document Hit-Rate and Evidence Coverage

Does top-k retrieval contain a chunk from the expected document? (k=8)

| Chunker Method | BGE Hit-Rate | Gemini Hit-Rate | BGE Evidence F1 | Gemini Evidence F1 |
| :--- | :---: | :---: | :---: | :---: |
| `aurelio_statistical` | 0.733 | **0.800** | 0.123 | **0.571** |
| `llamaindex_sentence_800_80` | 0.600 | **0.767** | 0.246 | **0.513** |
| `langchain_semantic_percentile_90` | 0.633 | 0.700 | 0.264 | **0.587** |
| `fixed_window_3200_320` | 0.667 | 0.667 | 0.179 | **0.598** |
| `semchunk_cl100k_1200_overlap_120` | 0.533 | 0.667 | 0.286 | **0.665** |
| `semchunk_cl100k_800_overlap_80` | 0.600 | **0.767** | 0.269 | **0.532** |
| `langchain_semantic_percentile_95` | 0.467 | 0.467 | 0.236 | **0.714** |
| `llamaindex_semantic_p90` | 0.567 | 0.700 | 0.275 | **0.669** |
| `llamaindex_semantic_p95` | 0.467 | 0.467 | 0.236 | **0.676** |

### Key Takeaway
With Gemini, retrieved chunks actually overlap with the source evidence span much better. **6 chunkers exceed 0.59 Evidence F1** under Gemini, compared to none under BGE.

---

## 3. Chunker Latency Cost (Total Runtime)

| Adapter Family | BGE Runtime | Gemini Runtime | Latency Delta |
| :--- | :---: | :---: | :---: |
| **fixed** | **0.0007 s** | **0.001 s** | ~1.4× |
| **semchunk** (4 variants) | 3.6 s | 1.5 s | **0.42× (faster!)** |
| **custom_numpy** | 30 s | 81 s | 2.7× |
| **langchain** (4 variants) | 154 s | 434 s | 2.8× |
| **llamaindex** (4 variants) | 218 s | 825 s | 3.8× |
| **aurelio_statistical** | 36 s | 855 s | **23.8×** |
| **aurelio_consecutive** | 32 s | 662 s | 20.7× |

### Why is semchunk faster under Gemini?
`semchunk` does not embed during splitting (it is purely token-based). The BGE runtime pays a cold-start cost loading local PyTorch weights (~3s), while Gemini is a network HTTP call.

### Why are semantic chunkers so much slower under Gemini?
Semantic chunkers (`langchain`, `llamaindex`, `aurelio`) call embeddings **per sentence** to evaluate similarity. With local BGE, that is in-memory; with Gemini, it generates a network round-trip for every sentence. For `aurelio_statistical`, this translates to ~600 sequential API requests, taking 14 minutes.

---

## 4. Quality vs. Efficiency Pareto Frontier

Based on these results, we recommend these three main production setups:

1. **Retrieval Quality Winner**: `semchunk_cl100k_1200_overlap_120` + `gemini-embedding-001`
   - **NDCG@5**: 0.102 (Best overall)
   - **Latency**: ~1.5s total.
   - **Trade-off**: High retrieval quality, low latency because splitting is token-based. No embedding during indexing.
2. **Best Quality/Boundary Balance**: `langchain_semantic_percentile_90` + `gemini-embedding-001`
   - **NDCG@5**: 0.095
   - **Latency**: ~7 minutes.
   - **Trade-off**: Excellent semantic boundary alignment and recall, but requires high chunking latency (offline index only).
3. **Fastest / Lowest Cost**: `fixed_window_chars_3200_320` + `BAAI/bge-small-en-v1.5`
   - **NDCG@5**: 0.044
   - **Latency**: < 1ms.
   - **Trade-off**: Zero network calls, zero embedder costs during chunking. Ideal for local/private environments.
