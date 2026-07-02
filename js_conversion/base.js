function makeChunkId(docId, index) {
  const paddedIndex = String(index).padStart(4, '0');
  return `${docId}::chunk_${paddedIndex}`;
}

module.exports = { makeChunkId };
