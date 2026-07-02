const { ChunkRecord } = require('./schemas');
const { makeChunkId } = require('./base');

class ConsecutiveChunker {
  constructor({ encoder, scoreThreshold = 0.3 } = {}) {
    this.encoder = encoder; // async (texts[]) => embeddings[][]
    this.scoreThreshold = scoreThreshold;
  }

  _cosineSimilarity(a, b) {
    let dot = 0, na = 0, nb = 0;
    for (let i = 0; i < a.length; i++) {
      dot += a[i] * b[i];
      na += a[i] * a[i];
      nb += b[i] * b[i];
    }
    return dot / (Math.sqrt(na) * Math.sqrt(nb) || 1);
  }

  async chunk(splits) {
    if (splits.length === 0) return [];
    
    const embeddings = await this.encoder(splits);
    const chunks = [];
    let startIdx = 0;

    for (let i = 1; i < splits.length; i++) {
      const sim = this._cosineSimilarity(embeddings[i - 1], embeddings[i]);
      if (sim < this.scoreThreshold) {
        chunks.push({
          splits: splits.slice(startIdx, i),
          isTriggered: true,
          triggeredScore: sim
        });
        startIdx = i;
      }
    }
    chunks.push({
      splits: splits.slice(startIdx),
      isTriggered: false,
      triggeredScore: null
    });

    return chunks;
  }
}

class CumulativeChunker {
  constructor({ encoder, scoreThreshold = 0.3 } = {}) {
    this.encoder = encoder; // async (texts[]) => embeddings[][]
    this.scoreThreshold = scoreThreshold;
  }

  _cosineSimilarity(a, b) {
    let dot = 0, na = 0, nb = 0;
    for (let i = 0; i < a.length; i++) {
      dot += a[i] * b[i];
      na += a[i] * a[i];
      nb += b[i] * b[i];
    }
    return dot / (Math.sqrt(na) * Math.sqrt(nb) || 1);
  }

  async chunk(splits) {
    const chunks = [];
    let startIdx = 0;
    const numSplits = splits.length;

    for (let i = 0; i < numSplits; i++) {
      if (i + 1 < numSplits) {
        let currentChunkText;
        if (i === 0) {
          currentChunkText = splits[i];
        } else {
          currentChunkText = splits.slice(startIdx, i + 1).join('\n');
        }
        const nextDoc = splits[i + 1];

        const embeds = await this.encoder([currentChunkText, nextDoc]);
        const sim = this._cosineSimilarity(embeds[0], embeds[1]);

        if (sim < this.scoreThreshold) {
          chunks.push({
            splits: splits.slice(startIdx, i + 1),
            isTriggered: true,
            triggeredScore: sim
          });
          startIdx = i + 1;
        }
      }
    }

    if (startIdx < numSplits) {
      chunks.push({
        splits: splits.slice(startIdx),
        isTriggered: false,
        triggeredScore: null
      });
    }

    return chunks;
  }
}

class AurelioBaseAdapter {
  constructor(encoder, methodName, minChunkChars = 150) {
    this.encoder = encoder;
    this.methodName = methodName;
    this.minChunkChars = minChunkChars;
  }

  _split(text) {
    return text.split(/(?<=[.?!])\s+/).map(s => s.trim()).filter(Boolean);
  }

  async chunkDocuments(documents) {
    const chunker = this._buildChunker();
    const rows = [];

    for (const doc of documents) {
      const splits = this._split(doc.text);
      const chunks = await chunker.chunk(splits);

      for (let idx = 0; idx < chunks.length; idx++) {
        const text = chunks[idx].splits.join(" ").trim();
        if (text.length < this.minChunkChars) {
          continue;
        }
        rows.push(new ChunkRecord(
          this.methodName,
          doc.docId,
          makeChunkId(doc.docId, idx + 1),
          text,
          1,
          null,
          null,
          {
            framework: 'semantic_chunkers',
            chunker: this.chunkerName,
            triggered_score: chunks[idx].triggeredScore,
            is_triggered: chunks[idx].isTriggered
          }
        ));
      }
    }
    return rows;
  }
}

class AurelioConsecutiveAdapter extends AurelioBaseAdapter {
  constructor(encoder, scoreThreshold = 0.3, methodName = 'aurelio_consecutive_bge_small_t030', minChunkChars = 150) {
    super(encoder, methodName, minChunkChars);
    this.scoreThreshold = scoreThreshold;
    this.chunkerName = 'consecutive';
  }

  _buildChunker() {
    return new ConsecutiveChunker({
      encoder: this.encoder,
      scoreThreshold: this.scoreThreshold
    });
  }
}

class AurelioCumulativeAdapter extends AurelioBaseAdapter {
  constructor(encoder, scoreThreshold = 0.3, methodName = 'aurelio_cumulative_bge_small_t030', minChunkChars = 150) {
    super(encoder, methodName, minChunkChars);
    this.scoreThreshold = scoreThreshold;
    this.chunkerName = 'cumulative';
  }

  _buildChunker() {
    return new CumulativeChunker({
      encoder: this.encoder,
      scoreThreshold: this.scoreThreshold
    });
  }
}

module.exports = {
  ConsecutiveChunker,
  CumulativeChunker,
  AurelioConsecutiveAdapter,
  AurelioCumulativeAdapter
};
