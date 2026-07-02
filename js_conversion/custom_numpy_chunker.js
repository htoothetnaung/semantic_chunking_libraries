const { ChunkRecord } = require('./schemas');
const { makeChunkId } = require('./base');
const { RecursiveCharacterTextSplitter } = require('./langchain_chunker');

function mergeShortDocuments(splitTexts, minLen) {
  const merged = [];
  for (const text of splitTexts) {
    const stripped = text.trim();
    if (!stripped) continue;
    if (merged.length > 0 && stripped.length < minLen) {
      merged[merged.length - 1] = `${merged[merged.length - 1]} ${stripped}`;
    } else {
      merged.push(stripped);
    }
  }
  return merged;
}

function cosineDistance(a, b) {
  let dot = 0, na = 0, nb = 0;
  for (let i = 0; i < a.length; i++) {
    dot += a[i] * b[i];
    na += a[i] * a[i];
    nb += b[i] * b[i];
  }
  const similarity = dot / (Math.sqrt(na) * Math.sqrt(nb) || 1);
  return 1 - Math.max(-1, Math.min(1, similarity));
}

function cosineDistances(embeddings) {
  const dists = [];
  for (let i = 1; i < embeddings.length; i++) {
    dists.push(cosineDistance(embeddings[i - 1], embeddings[i]));
  }
  return dists;
}

function getPercentile(values, pct) {
  if (values.length === 0) return 0;
  const sorted = [...values].sort((a, b) => a - b);
  const idx = Math.ceil((pct / 100) * sorted.length) - 1;
  return sorted[Math.max(0, Math.min(idx, sorted.length - 1))];
}

function getBreakpoints(embeddings, start, end, threshold) {
  const windowed = end !== null ? embeddings.slice(start, end) : embeddings.slice(start);
  if (windowed.length < 2) return [];

  const cdists = [];
  for (let i = 1; i < windowed.length; i++) {
    cdists.push(cosineDistance(windowed[i - 1], windowed[i]));
  }

  const diffThreshold = getPercentile(cdists, threshold * 100);
  const exceeding = [];
  for (let i = 0; i < cdists.length; i++) {
    if (cdists[i] >= diffThreshold) {
      exceeding.push(i);
    }
  }
  return exceeding;
}

function buildChunksStack(splitTexts, splitEmbeddings, lengthThreshold, percentileThreshold) {
  const S = [[0, splitTexts.length]];
  const allBreakpoints = new Set();

  while (S.length > 0) {
    let [idStart, idEnd] = S.pop();
    const localBreakpoints = getBreakpoints(splitEmbeddings, idStart, idEnd, percentileThreshold);
    
    // Shift indices by idStart
    const shifted = localBreakpoints.map(idx => idx + idStart);
    const updated = [idStart - 1, ...shifted, idEnd];

    let currentStart = idStart;
    for (const index of shifted) {
      const textGroup = splitTexts.slice(currentStart, index + 1);
      const textLen = textGroup.reduce((sum, t) => sum + t.length, 0);

      if (textGroup.length > 2 && textLen >= lengthThreshold) {
        S.push([currentStart, index]);
      }
      currentStart = index + 1;
    }

    // Add final segment check
    const lastGroup = splitTexts.slice(currentStart, idEnd);
    const lastLen = lastGroup.reduce((sum, t) => sum + t.length, 0);
    if (lastGroup.length > 2 && lastLen >= lengthThreshold) {
      S.push([currentStart, idEnd - 1]);
    }

    for (const val of updated) {
      allBreakpoints.add(val);
    }
  }

  const sorted = Array.from(allBreakpoints).sort((a, b) => a - b);
  // Return equivalent of sorted[1:-1]
  return sorted.slice(1, -1);
}

function buildSemanticGroups(splitTexts, breakpoints) {
  const groups = [];
  let start = 0;
  const endPoints = [...breakpoints, splitTexts.length - 1];

  for (const bp of endPoints) {
    const group = splitTexts.slice(start, bp + 1).join(" ").trim();
    if (group) {
      groups.append ? groups.push(group) : groups.push(group);
    }
    start = bp + 1;
  }
  return groups;
}

class CustomScipySemanticAdapter {
  constructor({
    embeddings,
    chunkSize = 800,
    chunkOverlap = 80,
    minChunkLen = 150,
    percentileThreshold = 0.80,
    lengthThreshold = 2500,
    methodName = 'custom_scipy_recursive_semantic_800_80_p80_len2500'
  } = {}) {
    this.embeddings = embeddings; // async (texts[]) => embeddings[][]
    this.chunkSize = chunkSize;
    this.chunkOverlap = chunkOverlap;
    this.minChunkLen = minChunkLen;
    this.percentileThreshold = percentileThreshold;
    this.lengthThreshold = lengthThreshold;
    this.methodName = methodName;
  }

  async chunkDocuments(documents) {
    // Split using recursive character splitter
    const splitter = new RecursiveCharacterTextSplitter({
      chunkSize: this.chunkSize,
      chunkOverlap: this.chunkOverlap,
      minChunkChars: 0 // allow short segments first to merge them
    });

    const rows = [];
    for (const doc of documents) {
      const initialSplits = splitter.splitText(doc.text);
      const splitTexts = mergeShortDocuments(initialSplits, this.minChunkLen);
      
      if (splitTexts.length === 0) continue;
      
      const splitEmbeddings = await this.embeddings(splitTexts);
      const breakpoints = buildChunksStack(
        splitTexts,
        splitEmbeddings,
        this.lengthThreshold,
        this.percentileThreshold
      );

      const semanticGroups = buildSemanticGroups(splitTexts, breakpoints);

      for (let idx = 0; idx < semanticGroups.length; idx++) {
        const text = semanticGroups[idx];
        rows.push(new ChunkRecord(
          this.methodName,
          doc.docId,
          makeChunkId(doc.docId, idx + 1),
          text,
          1,
          null,
          null,
          {
            base_split_count: splitTexts.length,
            breakpoints: breakpoints,
            cosine_distances: splitTexts.length > 1 ? cosineDistances(splitEmbeddings) : [],
            chunk_size: this.chunkSize,
            chunk_overlap: this.chunkOverlap,
            min_chunk_len: this.minChunkLen,
            percentile_threshold: this.percentileThreshold,
            length_threshold: this.lengthThreshold
          }
        ));
      }
    }
    return rows;
  }
}

module.exports = {
  CustomScipySemanticAdapter,
  mergeShortDocuments,
  cosineDistances,
  buildChunksStack,
  buildSemanticGroups
};
