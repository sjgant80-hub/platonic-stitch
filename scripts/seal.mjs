// seal.mjs — write SEAL.json: the hashes of every kernel, the sealed config and the pre-registered claims. Commit it BEFORE the sealed run is scored;
// the commit order is the proof that the design was fixed first. node scripts/seal.mjs
import fs from 'node:fs'; import path from 'node:path'; import crypto from 'node:crypto'; import { fileURLToPath } from 'node:url';
const ROOT = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '..');
const sha = (f) => crypto.createHash('sha256').update(fs.readFileSync(path.join(ROOT, f))).digest('hex');
const files = ['src/kernel.mjs', 'src/world.mjs', 'src/nn.mjs', 'src/jepa.mjs', 'src/align.mjs', 'src/analysis.mjs', 'src/train.mjs', 'data/sealed-config.json', 'CLAIMS.md', 'scripts/sealed-run.mjs', 'scripts/sealed-score.mjs'];
const seal = { sealedAt: new Date().toISOString(), note: 'Design, kernels and claims fixed before the sealed run was scored.', sha256: Object.fromEntries(files.map((f) => [f, sha(f)])) };
fs.writeFileSync(path.join(ROOT, 'SEAL.json'), JSON.stringify(seal, null, 1)); console.log('SEAL.json written for', files.length, 'files');
