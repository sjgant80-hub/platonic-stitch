// sealed-all.mjs — run every training of the sealed design (3 seeds × 6 regimes) with bounded parallelism: node scripts/sealed-all.mjs [concurrency=11]
import fs from 'node:fs'; import path from 'node:path'; import { spawn } from 'node:child_process'; import { fileURLToPath } from 'node:url';
const ROOT = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '..'), cfg = JSON.parse(fs.readFileSync(path.join(ROOT, 'data/sealed-config.json'), 'utf8'));
const conc = Number(process.argv[2] || 11), jobs = [];
for (const seed of cfg.modelSeeds) for (const [m, r] of cfg.runs) if (!fs.existsSync(path.join(ROOT, `out/sealed-raw/${m}-${r}-s${seed}.json`))) jobs.push([m, r, seed]);
let next = 0, failed = 0;
const worker = async () => { while (next < jobs.length) { const [m, r, s] = jobs[next++]; await new Promise((res) => { const p = spawn(process.execPath, ['scripts/sealed-run.mjs', m, r, String(s)], { cwd: ROOT, stdio: 'inherit' }); p.on('exit', (c) => { if (c) failed++; res(); }); }); } };
await Promise.all(Array.from({ length: conc }, worker));
console.log(failed ? `${failed} run(s) failed` : `all ${jobs.length} runs done`);
