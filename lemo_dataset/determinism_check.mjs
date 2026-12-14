// One-session statelessness check (spec SS9): load a demo ONCE via the
// upstream pipeline primitives, then render(t) in sequence and screenshot
// each. Usage: node determinism_check.mjs <repoRoot> <slug> <outDir> <t1,t2,...>
// Env PLAYWRIGHT_CHROME may point at a system chromium.
import fs from 'fs';
import path from 'path';
import { pathToFileURL } from 'url';

const [repo, slug, outDir, timesArg] = process.argv.slice(2);
if (!repo || !slug || !outDir || !timesArg) {
  console.error('usage: node determinism_check.mjs <repoRoot> <slug> <outDir> <t1,t2,...>');
  process.exit(2);
}
const pageMod = await import(pathToFileURL(path.join(repo, 'core/render/page.mjs')).href);
const demo = path.join(repo, 'styles', slug, 'demo');
fs.mkdirSync(outDir, { recursive: true });
const { browser, page } = await pageMod.openDemo(demo, { w: 1920, h: 1080, q: '', warnings: true });
const times = timesArg.split(',').map(Number);
const files = [];
for (let i = 0; i < times.length; i++) {
  await page.evaluate((t) => window.render(t), times[i]);
  const f = path.join(outDir, `seq_${i}.jpg`);
  await page.screenshot({ path: f, type: 'jpeg', quality: 92 });
  const lost = await pageMod.glLost(page);
  if (lost) { console.error(`WebGL context lost at t=${times[i]}: ${lost}`); process.exit(1); }
  files.push(f);
  console.log(f);
}
await browser.close();
pageMod.closeServer();
