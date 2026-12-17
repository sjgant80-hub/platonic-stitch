# platonic-stitch

### ▶ Live: **https://sjgant80-hub.github.io/platonic-stitch/**

Two AI text models, trained separately, joined by **one rotation** — run it in your own browser (WebGPU, WASM fallback, works offline after first load). No retraining, no paired fine-tuning, and no text leaves the tab.

A hands-on companion to **Randall Balestriero & Yann LeCun, _Proving and Improving the Platonic Representation Hypothesis with JEPAs_** ([arXiv:2610.39302](https://arxiv.org/abs/2610.39302), submitted 29 Oct 2026; Brown / NYU / AMI Labs). Supplier: AI Native Solutions. MIT.

## What runs live (your own numbers, from your own browser)

1. **JEPA lab (round 2).** Train an image encoder and four text encoders **from scratch, separately**, in your tab (WebGPU, WASM/CPU fallback) with the paper's objective (LeJEPA: invariance to the mean of the views + SIGReg, λ = 0.02): good views, masked-span bad views, prefix→continuation, and a next-token model. Live curves of mutual 10-NN against items seen, the Procrustes residual after ONE rotation, items-to-reach, a one-rotation captioner, a pair-free rotation, and rotation-vs-number-of-pairs.
2. **Train on your own text.** Paste items with two or more descriptions each; train good-view, bad-view and next-token encoders from scratch; read held-out scores next to a word-overlap reference; search your items; download the encoder.
3. **Bridge two pretrained encoders** (round 1, kept): learn one rotation from your pairs with transformers.js; before/after on held-out pairs; shuffled-pairs control; download the bridge.

## The sealed run (3 seeds, world seed never used while building; claims written before it was scored — CLAIMS.md, SEAL.json)

| text regime vs image encoder | mutual 10-NN | residual after one rotation (k = 8) |
|---|---|---|
| good views | **0.160** | **0.770** |
| masked spans | 0.061 | 0.914 |
| prefix → continuation | 0.068 | 0.939 |
| next-token | 0.073 | 0.935 |
| untrained encoders | 0.068 | 0.940 |

S1 (good > every other regime, every seed) cleared · S2 (lower residual, every seed) cleared · S3 (≥ 3× fewer items to reach next-token's alignment): **13.1×**, and next-token ends only 0.005 above the untrained floor, so the stronger reading is that no other regime ever reaches what good views have at 24,064 items (≥ 16×) · S4 (one-rotation captioner ≥ 3× chance) cleared at 1.3% exact against 0.3% chance. The direction of the paper's claim reproduces at 1,800 scenes and 3,000 steps; absolute cross-modal alignment is modest (R@1 1.4%), and the toy factor is not comparable to the paper's 42×. Seed-to-seed, same-regime encoders agree far more (image·good residual 0.07) than good-view text encoders do (0.59): agreement between seeds does not certify alignment with another modality, which is the critique's point (arXiv 2611.16182) and is measured on the page.

**Shrunk, and why:** MLP encoders (not ViT/BERT), a 1,800-scene procedural world, V = 2 views, no batch-norm, 3,000 steps, a compact pair-free method (not Schnaus et al.), a retrieval captioner (not a generative decoder): everything has to train in a browser tab.

## What is only cited to the paper (never reproduced here)

42× fewer training samples for good views than next-token prediction; a 109M-parameter text JEPA aligning better than LLMs up to 72B; the scaling law of alignment; captioning (CIDEr .838); the pair-free zero-shot results. Source: the paper's abstract.

## Our own honest negative

We tried this mechanism on composing tiny models — [femto-cube round 7](https://sjgant80-hub.github.io/femto-cube/) — and it came back **RED**: C1 77.5% against an 85% bar; the rotation-stitch tied a plain vote (245 = 245) and beat the no-rotation baseline by only +10. That test used four deterministic readings of one string, not independent good views, so it tested the combine, not the theorem. This page carries it in full.

## The trust rail

* `src/kernel.mjs` is the whole math (dot/cosine, Jacobi eigensolver, PCA, orthogonal Procrustes, linear CKA, retrieval scoring, views, curve sweeps). The live page runs **those exact bytes** (`<script type="text/plain" id="kernel-src">`, loaded as a module from a Blob); the page shows the SHA-256 it computed in your browser next to the gate record's.
* `src/brochure.mjs` — the cost-case arithmetic behind the calculator (your figures only; the "worked example" is labelled illustrative).
* `scripts/gate.mjs` — the witness mutation gate + hostile-input fuzz over both files; result in `out/gate.json` (kernel and test hashes included). `test/gate.test.mjs` fails CI if the record is stale. `scripts/quick-mutate.mjs` is a fast parallel, non-authoritative version for iterating.
* `test/page.test.mjs` — the UI gate: index.html is the fixpoint of `scripts/build.mjs`; embedded kernel byte-identical; no dead controls; every CSS var defined; anchors resolve; a11y basics; honesty strings present; no cosmology/PII; research-scale numbers only ever in a cited context.

```powershell
node --test test/*.test.mjs        # 149 tests
node scripts/build.mjs             # regenerate index.html (CI demands it is byte-identical)
node scripts/gate.mjs              # the authoritative mutation gate (local rail; needs the estate's witness module)
```

`scripts/reference-run.mjs` records a Node run of the same experiment (`out/reference-run.json`, shown on the page labelled *recorded by the builder*).

## Honest limits

The offered encoders are not JEPAs and several share web pair data, so their agreement is *consistent with* the paper's claim, not a test of its theorem. 112 hand-written scenes (two descriptions each, by one author) are a small set. Text-to-text is the easy case; no image encoder is run. See the page's "Limits we state ourselves".

---
Powered by the Konomi architecture, created by Thomas Frumkin.  
DSI (Distributed Synthetic Intelligence) and GEP by Gary W. Floyd, Lumiea Systems Research Division — ThunderStruck Service LLC.
