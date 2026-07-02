class DocumentRecord {
  constructor(docId, pdfFilename, text, metadata = {}) {
    this.docId = docId;
    this.pdfFilename = pdfFilename;
    this.text = text;
    this.metadata = metadata;
  }
}

class ChunkRecord {
  constructor(method, docId, chunkId, text, level = 1, startChar = null, endChar = null, metadata = {}) {
    this.method = method;
    this.docId = docId;
    this.chunkId = chunkId;
    this.text = text;
    this.level = level;
    this.startChar = startChar;
    this.endChar = endChar;
    this.metadata = metadata;
  }
}

module.exports = { DocumentRecord, ChunkRecord };
