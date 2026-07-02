const { ChunkRecord } = require('./schemas');
const { makeChunkId } = require('./base');

class LlamaIndexMethod {
  constructor({
    methodName,
    kind,
    chunkSize = 800,
    chunkOverlap = 80,
    breakpointPercentileThreshold = 95,
    bufferSize = 1,
    minChunkChars = 150
  }) {
    this.methodName = methodName;
    this.kind = kind; // 'sentence' or 'semantic'
    this.chunkSize = chunkSize;
    this.chunkOverlap = chunkOverlap;
    this.breakpointPercentileThreshold = breakpointPercentileThreshold;
    this.bufferSize = bufferSize;
    this.minChunkChars = minChunkChars;
  }
}

class LlamaIndexAdapter {
  constructor(embeddings, method) {
    this.embeddings = embeddings; // async (texts[]) => embeddings[][]
    this.method = method;
  }

  _cosineDistance(a, b) {
    let dot = 0, na = 0, nb = 0;
    for (let i = 0; i < a.length; i++) {
      dot += a[i] * b[i];
      na += a[i] * a[i];
      nb += b[i] * b[i];
    }
    const similarity = dot / (Math.sqrt(na) * Math.sqrt(nb) || 1);
    return 1 - Math.max(-1, Math.min(1, similarity));
  }

  _percentile(values, pct) {
    const sorted = [...values].sort((a, b) => a - b);
    const idx = Math.ceil((pct / 100) * sorted.length) - 1;
    return sorted[Math.max(0, Math.min(idx, sorted.length - 1))];
  }

  async chunkDocuments(documents) {
    const rows = [];

    for (const doc of documents) {
      let chunks = [];

      if (this.method.kind === 'sentence') {
        // Recursive text splitter style for sentence splits
        const separators = ["\n\n", "\n", ". ", " ", ""];
        let splitParts = [doc.text];

        for (const separator of separators) {
          const nextParts = [];
          let currentChunk = [];
          
          for (const part of splitParts) {
            if (part.length <= this.method.chunkSize) {
              nextParts.push(part);
              continue;
            }
            const items = part.split(separator);
            for (const item of items) {
              const trimmed = item.trim();
              if (!trimmed) continue;
              nextParts.push(trimmed);
            }
          }
          splitParts = nextParts;
        }

        // Merge split parts to match chunkSize with overlap
        let current = [];
        let currentLen = 0;
        for (const part of splitParts) {
          if (currentLen + part.length > this.method.chunkSize) {
            if (current.length > 0) {
              chunks.push(current.join(" "));
            }
            current = [part];
            currentLen = part.length;
          } else {
            current.push(part);
            currentLen += part.length + 1;
          }
        }
        if (current.length > 0) {
          chunks.push(current.join(" "));
        }
      } else if (this.method.kind === 'semantic') {
        // Split by sentences
        const sentences = doc.text.split(/(?<=[.?!])\s+/).map(s => s.trim()).filter(Boolean);
        if (sentences.length < 2) {
          chunks = [doc.text];
        } else {
          const embeds = await this.embeddings(sentences);
          const distances = [];
          for (let i = 1; i < embeds.length; i++) {
            distances.push(this._cosineDistance(embeds[i - 1], embeds[i]));
          }

          // LlamaIndex uses a percentile threshold to find breakpoints.
          // In LlamaIndex, the threshold is specified as percentile (e.g. 95).
          // Breakpoint occurs if distance > threshold.
          const threshold = this._percentile(distances, this.method.breakpointPercentileThreshold);
          const breakpoints = [];
          for (let i = 0; i < distances.length; i++) {
            if (distances[i] > threshold) {
              breakpoints.push(i + 1);
            }
          }

          let start = 0;
          for (const bp of breakpoints) {
            const chunkText = sentences.slice(start, bp).join(" ");
            chunks.push(chunkText);
            start = bp;
          }
          chunks.push(sentences.slice(start).join(" "));
        }
      }

      for (let idx = 0; idx < chunks.length; idx++) {
        const text = chunks[idx].trim();
        if (text.length < this.method.minChunkChars) {
          continue;
        }
        rows.push(new ChunkRecord(
          this.method.methodName,
          doc.docId,
          makeChunkId(doc.docId, idx + 1),
          text,
          1,
          null,
          null,
          {
            framework: 'llamaindex',
            kind: this.method.kind,
            chunk_size: this.method.chunkSize,
            chunk_overlap: this.method.chunkOverlap,
            breakpoint_percentile_threshold: this.method.breakpointPercentileThreshold
          }
        ));
      }
    }

    return rows;
  }
}

class LlamaIndexSemanticAdapter extends LlamaIndexAdapter {
  constructor(embeddings, breakpointPercentileThreshold = 95, bufferSize = 1, methodName = 'llamaindex_semantic_p95', minChunkChars = 150) {
    super(embeddings, new LlamaIndexMethod({
      methodName,
      kind: 'semantic',
      breakpointPercentileThreshold,
      bufferSize,
      minChunkChars
    }));
  }
}

module.exports = { LlamaIndexMethod, LlamaIndexAdapter, LlamaIndexSemanticAdapter };
