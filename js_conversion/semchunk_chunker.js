const { ChunkRecord } = require('./schemas');
const { makeChunkId } = require('./base');

// ===========================================================================
// Core Semchunk JS Port (Recursive Token-Boundary Splitter)
// ===========================================================================

const NON_WHITESPACE_STRUCTURAL_SPLITTERS = [
  '.', '?', '!', ';', ',', '(', ')',
  '\u201c', '\u201d', '\u2018', '\u2019', "'", '"', '`', '*',
  ':', '\u2014', '\u2026', '/', '\\', '\u2013', '&', '-',
];

const PRECEDER_WHITESPACE_PATTERNS = NON_WHITESPACE_STRUCTURAL_SPLITTERS
  .filter(c => /[^\w]/.test(c))
  .map(c => ({
    preceded: c,
    regex: new RegExp(`${escapeRegex(c)}(\\s)`),
  }));

const NEWLINE_RUNS = /[\r\n]{2,}/g;
const TAB_RUNS = /\t{2,}/g;
const WHITESPACE_RUNS = /\s{2,}/g;
const NEWLINE_CHAR = /[\r\n]/;
const WHITESPACE_CHAR = /\s/;

function escapeRegex(str) {
  return str.replace(/[.*+?^${}()|[\]\\]/g, '\\$&');
}

function bisectLeft(arr, x, lo = 0, hi = arr.length) {
  while (lo < hi) {
    const mid = (lo + hi) >>> 1;
    if (arr[mid] < x) lo = mid + 1;
    else hi = mid;
  }
  return lo;
}

function accumulate(arr, initial = 0) {
  const result = [initial];
  let sum = initial;
  for (let i = 0; i < arr.length; i++) {
    sum += arr[i];
    result.push(sum);
  }
  return result;
}

function _splitText(text) {
  const textContainsNewline = text.includes('\n') || text.includes('\r');
  if (textContainsNewline) {
    const runs = text.match(NEWLINE_RUNS);
    const splitter = runs ? runs.reduce((a, b) => (a.length >= b.length ? a : b)) : text.match(NEWLINE_CHAR)[0];
    return [splitter, true, text.split(splitter)];
  }

  if (text.includes('\t')) {
    const runs = text.match(TAB_RUNS);
    const splitter = runs ? runs.reduce((a, b) => (a.length >= b.length ? a : b)) : '\t';
    return [splitter, true, text.split(splitter)];
  }

  const whitespaceMatch = text.match(WHITESPACE_CHAR);
  if (whitespaceMatch) {
    const runs = text.match(WHITESPACE_RUNS);
    if (runs) {
      const splitter = runs.reduce((a, b) => (a.length >= b.length ? a : b));
      return [splitter, true, text.split(splitter)];
    } else {
      const splitter = whitespaceMatch[0];
      for (const { preceded, regex } of PRECEDER_WHITESPACE_PATTERNS) {
        const match = text.match(regex);
        if (match) {
          const matchedWS = match[1];
          const escapedPreceded = escapeRegex(preceded);
          return [matchedWS, true, text.split(new RegExp(`(?<=${escapedPreceded})${escapeRegex(matchedWS)}`))];
        }
      }
      return [splitter, true, text.split(splitter)];
    }
  }

  for (const splitter of NON_WHITESPACE_STRUCTURAL_SPLITTERS) {
    if (text.includes(splitter)) {
      return [splitter, false, text.split(splitter)];
    }
  }

  return ['', true, text.split('')];
}

function mergeSplits(text, splitStarts, splitterLen, cumLens, chunkSize, tokenCounter, start, high) {
  let average = 0.2;
  let low = start;
  const offset = cumLens[start];
  let target = offset + chunkSize * average;

  while (low < high) {
    const i = bisectLeft(cumLens, target, low, high);
    const midpoint = Math.min(i, high - 1);
    const chunkText = text.slice(splitStarts[start], splitStarts[midpoint] - splitterLen);
    const tokens = tokenCounter(chunkText);
    const localCum = cumLens[midpoint] - offset;

    if (localCum > 0 && tokens > 0) {
      average = localCum / tokens;
      target = offset + chunkSize * average;
    }

    if (tokens > chunkSize) {
      high = midpoint;
    } else {
      low = midpoint + 1;
    }
  }

  const end = low - 1;
  return [end, text.slice(splitStarts[start], splitStarts[end] - splitterLen)];
}

const memoizedCounters = new Map();

function chunk(text, chunkSize, tokenCounter, options = {}, _recursionDepth = 0, _start = 0) {
  const { memoize = true, offsets: returnOffsets = false, overlap = null } = options;

  let localChunkSize = chunkSize;
  let isFirstCall = _recursionDepth === 0;

  if (isFirstCall) {
    if (memoize && !memoizedCounters.has(tokenCounter)) {
      const cache = new Map();
      const original = tokenCounter;
      tokenCounter = (t) => {
        if (cache.has(t)) return cache.get(t);
        const count = original(t);
        cache.set(t, count);
        return count;
      };
      memoizedCounters.set(tokenCounter, tokenCounter);
    } else if (memoize) {
      tokenCounter = memoizedCounters.get(tokenCounter);
    }

    if (overlap != null) {
      const absOverlap = overlap < 1 ? Math.floor(chunkSize * overlap) : Math.min(overlap, chunkSize - 1);
      if (absOverlap > 0) {
        const unoverlappedChunkSize = chunkSize - absOverlap;
        localChunkSize = Math.min(absOverlap, unoverlappedChunkSize);
      }
    }
  }

  const [splitter, splitterIsWhitespace, splits] = _splitText(text);
  const splitterLen = splitter.length;
  const splitLens = splits.map(s => s.length + splitterLen);

  const computedStarts = [0];
  for (let i = 0; i < splits.length - 1; i++) {
    computedStarts.push(computedStarts[i] + splits[i].length + splitterLen);
  }
  const splitStarts = computedStarts;

  const numSplits = splits.length;
  const numSplitsPlusOne = numSplits + 1;
  const offsets = [];
  const chunks = [];

  let i = 0;
  while (i < numSplits) {
    const split = splits[i];
    const splitStart = _start + splitStarts[i];

    if (tokenCounter(split) > localChunkSize) {
      const [newChunks, newOffsets] = chunk(split, localChunkSize, tokenCounter, { memoize: false, offsets: true }, _recursionDepth + 1, splitStart);
      chunks.push(...newChunks);
      offsets.push(...newOffsets);
      i = i + 1;
    } else {
      const [nextI, newChunk] = mergeSplits(
        text, splitStarts, splitterLen, splitStarts, localChunkSize, tokenCounter, i, numSplitsPlusOne
      );
      chunks.push(newChunk);
      const splitEnd = _start + splitStarts[nextI] - splitterLen;
      offsets.push([splitStart, splitEnd]);
      i = nextI;
    }

    if (!splitterIsWhitespace && i < numSplits) {
      const lastChunkWithSplitter = chunks[chunks.length - 1] + splitter;
      if (tokenCounter(lastChunkWithSplitter) <= localChunkSize) {
        chunks[chunks.length - 1] = lastChunkWithSplitter;
        offsets[offsets.length - 1][1] += splitterLen;
      } else {
        const start = offsets.length > 0 ? offsets[offsets.length - 1][1] : splitStart;
        chunks.push(splitter);
        offsets.push([start, start + splitterLen]);
      }
    }
  }

  if (isFirstCall) {
    const filtered = chunks.map((c, idx) => [c, offsets[idx]]).filter(([c]) => c && !/^\s+$/.test(c));
    const finalChunks = filtered.map(([c]) => c);
    let finalOffsets = filtered.map(([, o]) => o);

    if (overlap != null && overlap !== 0 && finalChunks.length > 0) {
      const subchunkSize = localChunkSize;
      const numSubchunks = finalChunks.length;
      const subchunksPerChunk = Math.floor(chunkSize / subchunkSize);
      const subchunkStride = Math.floor((chunkSize - overlap) / subchunkSize);
      const numChunks = Math.max(1, Math.ceil((numSubchunks - subchunksPerChunk) / subchunkStride) + 1);
      finalOffsets = Array.from({ length: numChunks }, (_, idx) => {
        const start = idx * subchunkStride;
        const s = finalOffsets[start][0];
        const e = finalOffsets[Math.min(start + subchunksPerChunk, numSubchunks) - 1][1];
        return [s, e];
      });
      const overlappedChunks = finalOffsets.map(([s, e]) => text.slice(s, e));
      if (returnOffsets) return [overlappedChunks, finalOffsets];
      return overlappedChunks;
    }

    if (returnOffsets) return [finalChunks, finalOffsets];
    return finalChunks;
  }

  if (returnOffsets) return [chunks, offsets];
  return chunks;
}

function characterTokenCounter(text) {
  return Math.ceil(text.length / 4);
}

// ===========================================================================
// Adapter Class Implementation
// ===========================================================================

class SemchunkAdapter {
  constructor({
    tokenizerOrTokenCounter = characterTokenCounter,
    chunkSize = 800,
    overlap = 80,
    methodName = 'semchunk_cl100k_800_overlap_80',
    minChunkChars = 150
  } = {}) {
    this.tokenCounter = typeof tokenizerOrTokenCounter === 'function' 
      ? tokenizerOrTokenCounter 
      : characterTokenCounter;
    this.chunkSize = chunkSize;
    this.overlap = overlap;
    this.methodName = methodName;
    this.minChunkChars = minChunkChars;
  }

  chunkDocuments(documents) {
    const rows = [];
    for (const doc of documents) {
      const chunks = chunk(doc.text, this.chunkSize, this.tokenCounter, {
        overlap: this.overlap,
        offsets: false
      });

      for (let idx = 0; idx < chunks.length; idx++) {
        const text = chunks[idx].trim();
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
            chunk_size: this.chunkSize,
            overlap: this.overlap,
            token_counter: 'custom'
          }
        ));
      }
    }
    return rows;
  }
}

module.exports = { SemchunkAdapter, chunk, characterTokenCounter };
