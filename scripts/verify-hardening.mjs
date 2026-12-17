// verify-hardening.mjs — after the sealed run, the public edge of four kernels (world, nn, jepa, train) was hardened so malformed input returns null
// instead of throwing. This script re-trains sealed runs with the hardened kernels and checks that every checkpoint's features equal the sealed
// run's, byte for byte: node scripts/verify-hardening.mjs <modality> <regime> <seed> [...] → out/hardening-check.json (merged). Reads out/sealed-raw, never writes there.
import fs from 'node:fs'; import path from 'node:path'; import crypto from 'node:crypto'; import { fileURLToPath } from 'node:url';
import * as T from '../src/train.mjs'; import * as N from '../src/nn.mjs';
const ROOT = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '..'), cfg = JSON.parse(fs.readFileSync(path.join(ROOT, 'data/sealed-config.json'), 'utf8'));
const b64 = (f32) => Buffer.from(f32.buffer, f32.byteOffset, f32.byteLength).toString('base64');
const [modality, regime, seedArg] = process.argv.slice(2), seed = Number(seedArg), name = `${modality}-${regime}-s${seed}`;
const world = T.makeWorld(cfg.worldSeed, cfg.nVal, cfg.nTest), t0 = Date.now();
const r = await T.trainRun(N.cpuBackend, { modality, regime, seed, steps: cfg.steps, batch: cfg.batch, lr: cfg.lr, lambda: cfg.lambda, slices: cfg.slices, k: cfg.k, worldTrain: world.split.train, evalSets: world, evalAt: cfg.evalAt });
const sealed = JSON.parse(fs.readFileSync(path.join(ROOT, `out/sealed-raw/${name}.json`), 'utf8'));
const same = sealed.checkpoints.length === r.checkpoints.length && sealed.checkpoints.every((c, i) => c.step === r.checkpoints[i].step && c.val === b64(r.checkpoints[i].val) && c.test === b64(r.checkpoints[i].test) && c.loss === r.checkpoints[i].loss);
const hash = crypto.createHash('sha256').update(JSON.stringify(sealed.checkpoints.map((c) => [c.step, c.val, c.test]))).digest('hex').slice(0, 16);
const file = path.join(ROOT, 'out/hardening-check.json'), rec = fs.existsSync(file) ? JSON.parse(fs.readFileSync(file, 'utf8')) : { runs: {} };
rec.runs[name] = { identical: same, checkpoints: sealed.checkpoints.length, featuresHash: hash, secs: Math.round((Date.now() - t0) / 1000) }; rec.at = new Date().toISOString();
fs.writeFileSync(file, JSON.stringify(rec, null, 1)); console.log(name, same ? 'IDENTICAL to the sealed run' : 'DIFFERS from the sealed run', hash);
if (!same) process.exitCode = 1;
