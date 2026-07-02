const { ChunkRecord } = require('./schemas');
const { makeChunkId } = require('./base');

class LangChainMethod {
  constructor({
    methodName,
    kind,
    chunkSize = 800,
    chunkOverlap = 80,
    breakpointThresholdType = 'percentile',
    breakpointThresholdAmount = 95,
    minChunkChars = 150
  }) {
    this.methodName = methodName;
    this.kind = kind; // 'recursive' or 'semantic'
    this.chunkSize = chunkSize;
    this.chunkOverlap = chunkOverlap;
    this.breakpointThresholdType = breakpointThresholdType;
    this.breakpointThresholdAmount = breakpointThresholdAmount;
    this.minChunkChars = minChunkChars;
  }
}

class RecursiveCharacterTextSplitter {
  constructor({ chunkSize = 800, chunkOverlap = 80, separators = ["\n\n", "\n", ". ", " ", ""], minChunkChars = 150 } = {}) {
    this.chunkSize = chunkSize;
    this.chunkOverlap = chunkOverlap;
    this.separators = separators;
    this.minChunkChars = minChunkChars;
  }

  _tokenCount(text) {
    return Math.ceil(text.length / 4);
  }

  splitText(text) {
    return this._splitText(text, this.separators);
  }

  _splitText(text, separators) {
    const finalChunks = [];
    const [separator, ...restSeparators] = separators;

    if (separator === undefined || separator === "") {
      for (let i = 0; i < text.length; i += this.chunkSize) {
        const chunk = text.slice(i, i + this.chunkSize);
        if (chunk.length >= this.minChunkChars) {
          finalChunks.push(chunk);
        }
      }
      return finalChunks;
    }

    const splits = separator === "\n\n" ? text.split(/\n\s*\n/) :
                   separator === "\n" ? text.split("\n") :
                   text.split(separator);

    const chunks = [];
    let current = [];

    for (const split of splits) {
      const trimmed = split.trim();
      if (!trimmed) continue;

      const currentText = current.join(separator);
      const candidateText = current.length > 0 ? currentText + separator + trimmed : trimmed;

      if (this._tokenCount(candidateText) > this.chunkSize) {
        if (current.length > 0) {
          chunks.push(currentText);
        }

        if (this._tokenCount(trimmed) > this.chunkSize && restSeparators.length > 0) {
          const subChunks = this._splitText(trimmed, restSeparators);
          for (const sub of subChunks) {
            if (sub.length >= this.minChunkChars) {
              finalChunks.push(sub);
            }
          }
          current = [];
        } else {
          current = [trimmed];
        }
      } else {
        current.push(trimmed);
      }
    }

    if (current.length > 0) {
      chunks.push(current.join(separator));
    }

    const overlapped = [];
    const overlapTokens = Math.floor(this.chunkOverlap);
    for (let i = 0; i < chunks.length; i++) {
      let chunkText = chunks[i];
      if (overlapTokens > 0 && i > 0) {
        const prevChars = Math.min(overlapTokens * 4, chunks[i - 1].length);
        chunkText = chunks[i - 1].slice(-prevChars) + "\n" + chunkText;
      }
      if (chunkText.length >= this.minChunkChars) {
        overlapped.push(chunkText);
      }
    }

    finalChunks.push(...overlapped);
    return finalChunks;
  }
}

class SemanticChunker {
  constructor({ embeddings, bufferSize = 1, breakpointThresholdType = 'percentile', breakpointThresholdAmount = 95, sentenceSplitRegex = /(?<=[.?!])\s+/, minChunkChars = 150 } = {}) {
    this.embeddings = embeddings; // async function (texts[]) => embeddings[][]
    this.bufferSize = bufferSize;
    this.breakpointThresholdType = breakpointThresholdType;
    this.breakpointThresholdAmount = breakpointThresholdAmount;
    this.sentenceSplitRegex = sentenceSplitRegex;
    this.minChunkChars = minChunkChars;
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

  async splitText(text) {
    const sentences = text
      .split(this.sentenceSplitRegex)
      .map(s => s.trim())
      .filter(s => s.length > 0);

    if (sentences.length < 2) {
      return text.length >= this.minChunkChars ? [text] : [];
    }

    const embeddings = await this.embeddings(sentences);
    const distances = [];
    for (let i = 1; i < embeddings.length; i++) {
      distances.push(this._cosineDistance(embeddings[i - 1], embeddings[i]));
    }

    let threshold;
    if (this.breakpointThresholdType === "percentile") {
      threshold = this._percentile(distances, 100 - this.breakpointThresholdAmount);
    } else {
      const gradients = [];
      for (let i = 2; i < distances.length; i++) {
        gradients.push(Math.abs(distances[i] - distances[i - 1]));
      }
      threshold = this._percentile(gradients, 100 - this.breakpointThresholdAmount);
    }

    const breakpoints = [];
    for (let i = 0; i < distances.length; i++) {
      if (distances[i] > threshold) {
        breakpoints.push(i + 1);
      }
    }

    const chunks = [];
    let start = 0;
    for (const bp of breakpoints) {
      const chunkText = sentences.slice(start, bp).join(" ");
      if (chunkText.length >= this.minChunkChars) {
        chunks.push(chunkText);
      }
      start = bp;
    }
    const finalText = sentences.slice(start).join(" ");
    if (finalText.length >= this.minChunkChars) {
      chunks.push(finalText);
    }

    return chunks;
  }
}

class LangChainAdapter {
  constructor(embeddings, method) {
    this.embeddings = embeddings;
    this.method = method;
  }

  async chunkDocuments(documents) {
    let splitter;
    if (this.method.kind === 'recursive') {
      splitter = new RecursiveCharacterTextSplitter({
        chunkSize: this.method.chunkSize,
        chunkOverlap: this.method.chunkOverlap,
        minChunkChars: this.method.minChunkChars
      });
    } else if (this.method.kind === 'semantic') {
      splitter = new SemanticChunker({
        embeddings: this.embeddings,
        bufferSize: this.method.bufferSize,
        breakpointThresholdType: this.method.breakpointThresholdType,
        breakpointThresholdAmount: this.method.breakpointThresholdAmount,
        minChunkChars: this.method.minChunkChars
      });
    } else {
      throw new Error(`Unsupported LangChain method kind '${this.method.kind}'.`);
    }

    const rows = [];
    for (const doc of documents) {
      const chunks = this.method.kind === 'recursive' ? splitter.splitText(doc.text) : await splitter.splitText(doc.text);
      for (let idx = 0; idx < chunks.length; idx++) {
        const text = chunks[idx].trim();
        rows.push(new ChunkRecord(
          this.method.methodName,
          doc.docId,
          makeChunkId(doc.docId, idx + 1),
          text,
          1,
          null,
          null,
          {
            framework: 'langchain',
            kind: this.method.kind,
            chunk_size: this.method.chunkSize,
            chunk_overlap: this.method.chunkOverlap,
            breakpoint_threshold_type: this.method.breakpointThresholdType,
            breakpoint_threshold_amount: this.method.breakpointThresholdAmount
          }
        ));
      }
    }
    return rows;
  }
}

class LangChainSemanticAdapter extends LangChainAdapter {
  constructor(embeddings, breakpointThresholdType = 'percentile', breakpointThresholdAmount = 95, methodName = 'langchain_semantic_percentile_95', minChunkChars = 150) {
    super(embeddings, new LangChainMethod({
      methodName,
      kind: 'semantic',
      breakpointThresholdType,
      breakpointThresholdAmount,
      minChunkChars
    }));
  }
}

module.exports = {
  LangChainMethod,
  RecursiveCharacterTextSplitter,
  SemanticChunker,
  LangChainAdapter,
  LangChainSemanticAdapter
};
