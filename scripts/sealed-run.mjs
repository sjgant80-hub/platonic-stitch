// sealed-run.mjs — train ONE encoder of the sealed design on the CPU: node scripts/sealed-run.mjs <image|text> <good|bad|prefix|nt> <modelSeed> [config.json]
// Writes out/sealed-raw/<modality>-<regime>-s<seed>.json (checkpoint features, as base64 Float32). The kernels are the very files the page runs.
import fs from 'node:fs';
import path from 'node:path';
import crypto from 'node:crypto';
import { fileURLToPath } from 'node:url';
import * as T from '../src/train.mjs';
import * as N from '../src/nn.mjs';

const ROOT = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '..');
const [modality, regime, seedArg, cfgPath] = process.argv.slice(2);
const cfg = JSON.parse(fs.readFileSync(cfgPath || path.join(ROOT, 'data/sealed-config.json'), 'utf8'));
const seed = Number(seedArg);
const b64 = (f32) => Buffer.from(f32.buffer, f32.byteOffset, f32.byteLength).toString('base64');
const world = T.makeWorld(cfg.worldSeed, cfg.nVal, cfg.nTest), t0 = Date.now();
const r = await T.trainRun(N.cpuBackend, { modality, regime, seed, steps: cfg.steps, batch: cfg.batch, lr: cfg.lr, lambda: cfg.lambda, slices: cfg.slices, k: cfg.k, worldTrain: world.split.train, evalSets: world, evalAt: cfg.evalAt });
const out = { modality, regime, seed, worldSeed: cfg.worldSeed, steps: cfg.steps, secs: (Date.now() - t0) / 1000, feat: r.checkpoints[0].feat,
  checkpoints: r.checkpoints.map((c) => ({ step: c.step, samples: c.samples, observations: c.observations, loss: c.loss, val: b64(c.val), test: b64(c.test) })) };
const dir = path.join(ROOT, 'out/sealed-raw'); fs.mkdirSync(dir, { recursive: true });
const file = path.join(dir, `${modality}-${regime}-s${seed}.json`), body = JSON.stringify(out);
fs.writeFileSync(file, body);
console.log(`${modality}-${regime}-s${seed} done in ${out.secs.toFixed(0)}s · sha256 ${crypto.createHash('sha256').update(body).digest('hex').slice(0, 16)}`);
