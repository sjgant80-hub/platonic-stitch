# platonic-stitch

### ▶ Live: **https://sjgant80-hub.github.io/platonic-stitch/**

Two AI text models, trained separately, joined by **one rotation** — run it in your own browser (WebGPU, WASM fallback, works offline after first load). No retraining, no paired fine-tuning, and no text leaves the tab.

A hands-on companion to **Randall Balestriero & Yann LeCun, _Proving and Improving the Platonic Representation Hypothesis with JEPAs_** ([arXiv:2610.39302](https://arxiv.org/abs/2610.39302), submitted 29 Oct 2026; Brown / NYU / AMI Labs). Supplier: AI Native Solutions. MIT.

## What runs live (your own numbers, from your own browser)

1. **Rotation-stitch.** Load two separately-trained encoders with transformers.js. From a handful of anchor pairs (two genuine descriptions of one scene) learn **one orthogonal map** (Procrustes). Score on 40 held-out scenes **before vs after**, with controls (pairings shuffled → chance; encoder A on its own views → ceiling; linear CKA). Search encoder A's index with encoder B's reading of your own text, *through* the rotation.
2. **Good views vs bad views, at toy scale.** The same rotation learned from two genuine descriptions vs prefix→continuation vs two corruptions of one description; the curve is drawn live as you add pairs. A toy analogue of the *direction* of the paper's Figure 1 — **not** its 42× result, and a different mechanism (the view type shapes the anchor pairs here, not the encoders' training).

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
node --test test/*.test.mjs        # 58 tests, including the single-defect guard table and the never-throws battery
node scripts/build.mjs             # regenerate index.html (CI demands it is byte-identical)
node scripts/gate.mjs              # the authoritative mutation gate (local rail; needs the estate's witness module)
```

`scripts/reference-run.mjs` records a Node run of the same experiment (`out/reference-run.json`, shown on the page labelled *recorded by the builder*).

## Honest limits

The offered encoders are not JEPAs and several share web pair data, so their agreement is *consistent with* the paper's claim, not a test of its theorem. 112 hand-written scenes (two descriptions each, by one author) are a toy. Text-to-text is the easy case; no image encoder is run. See the page's "Limits we state ourselves".
