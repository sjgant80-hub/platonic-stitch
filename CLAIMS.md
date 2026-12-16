# Round 2 — sealed claims (written BEFORE the sealed run was scored)

**Design.** Image and text encoders are trained **from scratch**, **separately**, on a procedural world of 1,800 scenes (two objects, 6 shapes × 5 colours each, two orientations), rendered as 16×16 images and as captions with their own nuisance (image: camera shift, size, hue, background, noise; text: synonyms, clause order, opener, verb). Objective: **LeJEPA** (invariance to the mean of the views + SIGReg, λ = 0.02), the objective the experiments of Balestriero & LeCun (arXiv 2610.39302) train with. Four text regimes: **good views** (two captions of one scene), **bad views** (two maskings of one caption), **prefix → continuation** (next-token's positives, as a JEPA), and a **next-token** model (causal, tied softmax head). Image regimes: good (two renders) and bad (two corruptions of one render). 3 model seeds, a **fresh world seed (7771217)** that was never used while developing, 300 validation and 300 test scenes the encoders never train on, 3,000 steps × 128 items.

**Measured** the way the paper measures: mutual 10-NN (fits nothing); ONE rotation fitted on validation pairs, then R@1/R@5 and the Procrustes residual E‖Qa − b‖²/2k on whitened test embeddings (primary k = 8; k = 4, 8, 16, 32 reported).

**Claims (each is a bar; the result is reported whether or not it clears it).**

| id | claim | bar |
|---|---|---|
| S1 | at the end of training, the good-view text JEPA aligns with the good-view image JEPA better than the bad-view JEPA, the prefix→continuation JEPA and next-token | higher mutual 10-NN in **every** seed, against each |
| S2 | the Procrustes residual after one rotation (k = 8) is lower for good views | lower in **every** seed, against each |
| S3 | the toy-scale analogue of the paper's sample-efficiency claim | good views reach next-token's final mutual 10-NN with **≥ 3×** fewer training items (the paper reports 42× at research scale; this number is not comparable to it) |
| S4 | the one-rotation captioner (image → nearest caption, rotation fitted on 300 pairs) | good-view text encoder: exact-scene retrieval **≥ 3× chance** |

**Exploratory (reported, no bar):** alignment of every regime against its untrained (step-0) self; image-bad vs image-good as the partner; seed-to-seed agreement of the same regime (the question raised by arXiv 2611.16182); R@1 against the number of pairs used to fit the rotation; the pair-free rotation; the captioner at 16 pairs.

**Honest scope.** Small MLP encoders (not ViT/BERT), a 1,800-state world (not web data), V = 2 views per item (not 8), no batch-norm in the projector, 3,000 steps. Shrunk on purpose, stated on the page.
