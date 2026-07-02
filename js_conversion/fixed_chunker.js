const { ChunkRecord } = require('./schemas');
const { makeChunkId } = require('./base');

class FixedWindowAdapter {
  constructor(chunkChars = 3200, overlapChars = 320, methodName = 'fixed_window_chars_3200_320') {
    if (chunkChars <= 0) {
      throw new Error('chunkChars must be positive');
    }
    if (overlapChars < 0 || overlapChars >= chunkChars) {
      throw new Error('overlapChars must be >= 0 and smaller than chunkChars');
    }
    this.chunkChars = chunkChars;
    this.overlapChars = overlapChars;
    this.methodName = methodName;
  }

  chunkDocuments(documents) {
    const chunks = [];
    const step = this.chunkChars - this.overlapChars;

    for (const doc of documents) {
      let index = 1;
      for (let start = 0; start < doc.text.length; start += step) {
        const end = Math.min(start + this.chunkChars, doc.text.length);
        const text = doc.text.slice(start, end).trim();
        if (text) {
          chunks.push(new ChunkRecord(
            this.methodName,
            doc.docId,
            makeChunkId(doc.docId, index),
            text,
            1,
            start,
            end
          ));
          index++;
        }
        if (end >= doc.text.length) {
          break;
        }
      }
    }
    return chunks;
  }
}

module.exports = { FixedWindowAdapter };
