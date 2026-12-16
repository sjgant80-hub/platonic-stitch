// sizeMB = real file sizes of the ONNX weights on the Hub (text_model*.onnx for CLIP), read from the Hub API 2026-12-16.
// The encoder menu. Every one is a small, separately trained text encoder from the Xenova ONNX mirror of the original
// release, loaded in the visitor's browser by transformers.js. `pooling`/`prefix` follow each model's own card.
// None of these is a JEPA, and several were trained on overlapping pair data — the page says so (see "Read this before
// you read the numbers"): agreement here is *consistent with* the theorem, it does not test it.
export const MODELS = [
  { id: 'Xenova/all-MiniLM-L6-v2', label: 'all-MiniLM-L6-v2', family: 'sentence-transformers', dim: 384, pooling: 'mean', prefix: '', sizeMB: { q8: 23, fp32: 90.4 } },
  { id: 'Xenova/all-MiniLM-L12-v2', label: 'all-MiniLM-L12-v2', family: 'sentence-transformers', dim: 384, pooling: 'mean', prefix: '', sizeMB: { q8: 34, fp32: 133.1 } },
  { id: 'Xenova/paraphrase-MiniLM-L3-v2', label: 'paraphrase-MiniLM-L3-v2', family: 'sentence-transformers', dim: 384, pooling: 'mean', prefix: '', sizeMB: { q8: 17.5, fp32: 69 } },
  { id: 'Xenova/bge-small-en-v1.5', label: 'bge-small-en-v1.5', family: 'BAAI', dim: 384, pooling: 'cls', prefix: '', sizeMB: { q8: 34, fp32: 133.1 } },
  { id: 'Xenova/gte-small', label: 'gte-small', family: 'Alibaba DAMO', dim: 384, pooling: 'mean', prefix: '', sizeMB: { q8: 34, fp32: 133.1 } },
  { id: 'Xenova/e5-small-v2', label: 'e5-small-v2', family: 'Microsoft', dim: 384, pooling: 'mean', prefix: 'query: ', sizeMB: { q8: 34, fp32: 133.1 } },
  { id: 'Xenova/clip-vit-base-patch32', label: 'CLIP ViT-B/32 (text tower)', family: 'OpenAI CLIP', dim: 512, kind: 'clip-text', sizeMB: { q8: 64.5, fp32: 254.1 } },
];
export const DEFAULT_A = 'Xenova/all-MiniLM-L6-v2';
export const DEFAULT_B = 'Xenova/bge-small-en-v1.5';
