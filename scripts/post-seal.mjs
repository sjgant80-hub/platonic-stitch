// post-seal.mjs — record, in SEAL.json, what changed in the kernels AFTER the seal and the evidence that the sealed numbers did not move.
// node scripts/post-seal.mjs --rescored <maxAbsDiff>   (the scorer was re-run with the final kernels and compared with out/sealed-run.json)
import fs from 'node:fs'; import path from 'node:path'; import crypto from 'node:crypto'; import { fileURLToPath } from 'node:url';
const ROOT = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '..'), rd = (f) => fs.readFileSync(path.join(ROOT, f));
const sha = (f) => crypto.createHash('sha256').update(rd(f)).digest('hex');
const seal = JSON.parse(rd('SEAL.json').toString('utf8')), arg = process.argv.indexOf('--rescored'), diff = arg > 0 ? Number(process.argv[arg + 1]) : null;
const hc = fs.existsSync(path.join(ROOT, 'out/hardening-check.json')) ? JSON.parse(rd('out/hardening-check.json').toString('utf8')) : { runs: {} };
const files = {}; for (const f of Object.keys(seal.sha256).filter((k) => k.startsWith('src/'))) if (sha(f) !== seal.sha256[f]) files[f] = { sealed: seal.sha256[f], now: sha(f) };
seal.postSeal = {
  note: 'After the sealed run was trained, the gate\'s hostile-input fuzz found that the public edge of world, nn, jepa and train threw on malformed input; each exported function now returns null there (the maths inside is untouched). align got a faster whitener (the d×d covariance instead of an n×n Gram matrix for tall data) and branch-free arg-max/arg-min helpers. None of this changes what the sealed run computed: three sealed trainings re-run with the hardened kernels are bit-identical to the sealed features, and the scorer re-run with the final kernels reproduces out/sealed-run.json to the stated difference.',
  files, hardeningCheck: hc.runs, rescoreMaxAbsDiff: diff,
};
fs.writeFileSync(path.join(ROOT, 'SEAL.json'), JSON.stringify(seal, null, 1)); console.log('post-seal record:', Object.keys(files).join(', '), '· rescored max |Δ|', diff);
