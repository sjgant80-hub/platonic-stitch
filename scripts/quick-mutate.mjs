// quick-mutate.mjs — a fast, parallel, NON-AUTHORITATIVE version of the witness gate, for iterating on tests. It runs the
// same single-point mutants (witness's own `mutants()`) but each in its own throw-away copy of src+test, several at once,
// so it never touches the real source and can't race with anything. The authoritative gate is scripts/gate.mjs.
// usage: node scripts/quick-mutate.mjs src/kernel.mjs test/kernel.test.mjs[,test/other.test.mjs] [conc=6]
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import { spawn } from 'node:child_process';
import { pathToFileURL, fileURLToPath } from 'node:url';

const ROOT = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '..');
const W = process.env.WITNESS || path.join(os.homedir(), '.claude', 'claudedidy', '.witness', 'witness.mjs');
const { mutants } = await import(pathToFileURL(W).href);
const [SRC = 'src/kernel.mjs', TEST = 'test/kernel.test.mjs', CONC = '6'] = process.argv.slice(2);
const orig = fs.readFileSync(path.join(ROOT, SRC), 'utf8');
const ms = mutants(orig);
const base = JSON.parse(fs.readFileSync(path.join(ROOT, 'witness.baseline.json'), 'utf8'));
const baseSet = new Set(base.map((b) => `${b.mutation} :: ${b.snippet}`));
const tmpRoot = fs.mkdtempSync(path.join(os.tmpdir(), 'qm-'));
const survived = []; let killed = 0, ignored = 0, next = 0;
async function worker(id) {
  const dir = path.join(tmpRoot, 'w' + id); fs.mkdirSync(path.join(dir, 'src'), { recursive: true }); fs.mkdirSync(path.join(dir, 'test'), { recursive: true }); fs.mkdirSync(path.join(dir, 'data'), { recursive: true });
  for (const f of fs.readdirSync(path.join(ROOT, 'src'))) fs.copyFileSync(path.join(ROOT, 'src', f), path.join(dir, 'src', f));
  for (const f of fs.readdirSync(path.join(ROOT, 'test'))) fs.copyFileSync(path.join(ROOT, 'test', f), path.join(dir, 'test', f));
  for (const f of fs.readdirSync(path.join(ROOT, 'data'))) fs.copyFileSync(path.join(ROOT, 'data', f), path.join(dir, 'data', f));
  while (next < ms.length) {
    const m = ms[next++];
    fs.writeFileSync(path.join(dir, SRC), m.source);
    const code = await new Promise((res) => {
      const p = spawn(process.execPath, ['--test', ...TEST.split(',')], { cwd: dir, stdio: 'ignore' });
      const t = setTimeout(() => p.kill('SIGKILL'), 30000);
      p.on('exit', (c) => { clearTimeout(t); res(c); });
    });
    if (code === 0) {
      const line = (orig.split('\n')[m.line - 1] || '').trim().slice(0, 90);
      const sig = `${m.from} → ${m.to} :: ${line}`;
      if (baseSet.has(sig)) ignored++; else survived.push({ line: m.line, mutation: `${m.from} → ${m.to}`, snippet: line, mutated: (m.source.split('\n')[m.line - 1] || '').trim().slice(0, 240) });
    } else killed++;
  }
}
await Promise.all(Array.from({ length: Number(CONC) }, (_, i) => worker(i)));
survived.sort((a, b) => a.line - b.line);
for (const s of survived) console.log(`SURVIVED line ${s.line}: ${s.mutation} :: ${s.mutated || s.snippet}`);
console.log(`${SRC}: ${killed}/${ms.length} killed · ${survived.length} survived · ${ignored} reviewed-equivalent`);
fs.rmSync(tmpRoot, { recursive: true, force: true });
process.exit(survived.length ? 1 : 0);
