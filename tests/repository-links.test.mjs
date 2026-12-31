import assert from 'node:assert/strict';
import test from 'node:test';
import { existsSync } from 'node:fs';
import { readFile, readdir } from 'node:fs/promises';
import { dirname, join, relative, resolve } from 'node:path';
import { fileURLToPath } from 'node:url';
import { readCatalog } from '../scripts/catalog.mjs';
import { isMapPaper } from '../src/publication.ts';

const root = fileURLToPath(new URL('../', import.meta.url));

async function markdownFiles(folder) {
  const files = [];
  for (const item of await readdir(folder, { withFileTypes: true })) {
    const path = join(folder, item.name);
    if (item.isFile() && path.endsWith('.md')) files.push(path);
    if (item.isDirectory() && (folder !== root || [
      '.github', 'archive', 'assets', 'data', 'docs', 'literature', 'maintenance', 'public', 'research',
    ].includes(item.name))) files.push(...await markdownFiles(path));
  }
  return files;
}

// The repository uses explicit IDs in generated tables and simple GitHub
// headings elsewhere. Preserve combining marks such as emoji variation selectors.
function anchors(text) {
  const ids = new Set(Array.from(text.matchAll(/<a (?:id|name)="([^"]+)"/g), m => m[1]));
  for (const [, heading] of text.matchAll(/^#+ (.+)$/gm)) {
    const slug = heading.toLowerCase().trim().replace(/\[([^\]]+)\]\([^)]+\)/g, '$1')
      .replace(/<[^>]+>/g, '').replace(/[^\p{L}\p{N}\p{M} _-]/gu, '').replace(/ /g, '-');
    let id = slug;
    for (let suffix = 1; ids.has(id); suffix++) id = `${slug}-${suffix}`;
    ids.add(id);
  }
  return ids;
}

test('local Markdown links, including the historical paper navigation, resolve offline', async () => {
  const docs = new Map();
  for (const file of await markdownFiles(root)) {
    const text = await readFile(file, 'utf8');
    docs.set(file, { text, ids: anchors(text) });
  }
  const broken = [];
  for (const [file, { text }] of docs) {
    for (const [, angle, plain] of text.matchAll(/\]\((?:<([^>]+)>|([^)\s<>]+))\)/g)) {
      const href = angle ?? plain;
      if (/^(?:[a-z]+:|\/\/)/i.test(href)) continue;
      const [path, id] = href.split('#').map(decodeURIComponent);
      const target = path ? resolve(dirname(file), path) : file;
      if (!existsSync(target) || (id && target.endsWith('.md') && !docs.get(target)?.ids.has(id))) {
        broken.push(`${relative(root, file)} → ${href}`);
      }
    }
  }
  assert.deepEqual(broken, []);
});

test('the static README map and the interactive map contain the same paper stations', async () => {
  const svg = await readFile(join(root, 'output/vad-research-route-map.svg'), 'utf8');
  const ids = Array.from(svg.matchAll(/\bdata-paper="([^"]+)"/g), m => m[1]);
  const catalog = await readCatalog();
  assert.deepEqual(ids.sort(), catalog.papers.filter(isMapPaper).map(p => p.id).sort());
});
