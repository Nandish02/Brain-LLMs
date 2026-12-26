// Draws the README renders from the same scene as docs/.
//   npm install --no-save playwright-core   (uses the installed Chrome; ffmpeg makes the GIF)
//   node scripts/render_views.mjs
import { chromium } from 'playwright-core';
import { execFileSync } from 'node:child_process';
import { createServer } from 'node:http';
import { mkdtempSync, readFileSync, existsSync, mkdirSync } from 'node:fs';
import { extname, join, dirname } from 'node:path';
import { fileURLToPath } from 'node:url';
import { tmpdir } from 'node:os';

const root = join(dirname(fileURLToPath(import.meta.url)), '..');
const types = { '.html': 'text/html', '.js': 'text/javascript', '.css': 'text/css', '.json': 'application/json' };
const server = createServer((req, res) => {
  const file = join(root, 'docs', req.url.split('?')[0].replace(/\/$/, '/index.html'));
  if (!existsSync(file)) return res.writeHead(404).end();
  res.writeHead(200, { 'content-type': types[extname(file)] ?? 'text/plain' }).end(readFileSync(file));
}).listen(0);

const browser = await chromium.launch({ channel: 'chrome' });
async function open(width, height, scale) {
  const page = await browser.newPage({ viewport: { width, height }, deviceScaleFactor: scale });
  await page.goto(`http://localhost:${server.address().port}/?shot=1`);
  await page.waitForFunction(() => window.brainViewer);
  return (path, ...args) => page.evaluate(a => window.brainViewer.show(...a), args).then(() => page.screenshot({ path }));
}

async function spin() {
  const draw = await open(720, 450, 1), dir = mkdtempSync(join(tmpdir(), 'spin-')), frames = 60;
  for (let i = 0; i < frames; i++) {
    const a = Math.PI + (2 * Math.PI * i) / frames;
    await draw(join(dir, `${String(i).padStart(3, '0')}.png`), { model: 'BERT-base', layer: '8', mode: 'cortex' }, [Math.cos(a), Math.sin(a), 0.22], 350);
  }
  execFileSync('ffmpeg', ['-y', '-loglevel', 'error', '-framerate', '12', '-i', join(dir, '%03d.png'),
    '-vf', 'split[a][b];[a]palettegen=max_colors=128[p];[b][p]paletteuse=dither=bayer:bayer_scale=4', join(root, 'assets', 'brain_spin.gif')]);
}

async function stills() {
  const best = { 'BERT-base': 8, 'OPT-125M': 6, 'GPT-2 (4-back)': 4, 'Mamba-370M': 10, 'OPT-350M': 2, 'XLM-RoBERTa': 6 };
  const dir = join(root, 'assets', 'renders');
  mkdirSync(dir, { recursive: true });
  const draw = await open(560, 400, 2);
  for (const [model, layer] of Object.entries(best))
    for (const side of ['left', 'right'])
      await draw(join(dir, `${model.replace(/[^\w]+/g, '_')}_L${layer}_${side}.png`), { model, layer: String(layer), mode: 'cortex' }, side, 400);
}

await Promise.all([spin(), stills()]);
await browser.close();
server.close();
