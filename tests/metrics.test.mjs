import assert from 'node:assert/strict';
import test from 'node:test';
import { readCatalog, validateCatalog } from '../scripts/catalog.mjs';
import { renderBenchmarks, renderMetrics } from '../scripts/generate-catalog.mjs';
import { buildDatasets } from '../src/build-atlas.ts';
import { rankings } from '../src/metric-example.ts';

const catalog = await readCatalog();
const find = (c, id = 'a2seek-data') => c.datasets.find(d => d.id === id);
const guide = renderMetrics(catalog);
const cards = renderBenchmarks(catalog);

test('the ranking example agrees with pairwise ROC-AUC and precision at each positive rank', () => {
  for (const { frames, auc, ap } of rankings) {
    const positive = frames.map((_, i) => i).filter(i => frames[i]);
    const negative = frames.map((_, i) => i).filter(i => !frames[i]);
    const wins = positive.flatMap(i => negative.filter(j => i < j)).length;
    assert.equal(auc, wins / (positive.length * negative.length));
    assert.equal(auc, .75);
    const area = positive.reduce((sum, i) => sum + frames.slice(0, i + 1).filter(Boolean).length / (i + 1), 0);
    assert.equal(ap, area / positive.length);
    assert.ok(guide.includes(`${(ap * 100).toFixed(1)}%`));
  }
  assert.ok(rankings[0].ap > rankings[1].ap);
});

test('every metric links both ways between definitions and its documented use', () => {
  for (const m of catalog.metrics) {
    const row = guide.split('\n').find(s => s.includes(`id="metric-${m.id}"`));
    assert.ok(row?.includes(m.evidence.url), m.id);
    assert.ok(row.includes(m.direction === 'higher' ? '↑' : '↓'));
    for (const d of catalog.datasets.filter(d => d.evaluation?.rows?.some(r => r.metrics.includes(m.id)))) {
      assert.ok(row.includes(`benchmarks.md#dataset-${d.id}>`), m.id);
      const card = cards.split(`id="dataset-${d.id}"`)[1].split('</details>')[0];
      assert.ok(card.includes(`metrics.md#metric-${m.id}>`), d.id);
      for (const source of d.evaluation.sources) assert.ok(card.includes(source.url), source.note);
    }
  }
});

test('A2Seek separates the two file repositories and the historical Table 3 scores from ranked AP', () => {
  const d = find(catalog);
  assert.equal(d.availability.status, 'available');
  assert.deepEqual(d.availability.resources.map(r => r.url), [
    'https://huggingface.co/datasets/tiu2mo/A2Seek',
    'https://huggingface.co/datasets/tiu2mo/A2Seek-Videos',
  ]);
  const card = cards.split('id="dataset-a2seek-data"')[1].split('</details>')[0];
  for (const r of d.availability.resources) assert.ok(card.includes(`(<${r.url}>)`));
  assert.doesNotMatch(card, /未核验下载|待核验/);
  assert.match(card, /metric-a2-apc/);
  assert.match(card, /metric-a2-hit/);
  assert.match(card, /a2seek\/table3\.py/);
  assert.doesNotMatch(card, /metric-ap>/);
  assert.equal(find(catalog, 'xd-violence').evaluation.rows[0].metrics[0], 'ap');
});

test('reader data retains source-backed protocols but omits unused artwork and source archives', () => {
  const data = buildDatasets(catalog);
  for (const d of data) {
    assert.deepEqual(d.evaluation, find(catalog, d.id).evaluation);
    assert.deepEqual(d.availability, find(catalog, d.id).availability);
    assert.ok(!('thumbnail' in d || 'sources' in d));
    if (d.evaluation?.role) assert.equal(d.evaluation.rows, undefined);
  }
  for (const id of ['black-swan-suite', 'expert-ad', 'av-tau']) {
    assert.equal(find(catalog, id).availability.status, 'gated');
    const card = cards.split(`id="dataset-${id}"`)[1].split('</details>')[0];
    assert.ok(card.includes(encodeURIComponent('需授权')));
    assert.ok(!card.includes(encodeURIComponent('下载')));
  }
});

test('invalid metric IDs, evidence and access claims are rejected before a release', () => {
  for (const [change, expected] of [
    [(c, d) => { d.evaluation.rows[0].metrics = ['unknown']; }, /unknown metric/],
    [(c, d) => { d.evaluation.rows[0].metrics = ['auc', 'auc']; }, /duplicate metric/],
    [(c, d) => { d.evaluation.role = 'training'; }, /role cannot/],
    [(c, d) => { d.evaluation.sources = []; }, /evaluation.sources/],
    [(c, d) => { d.evaluation.rows = []; }, /evaluation.rows/],
    [(c, d) => { d.availability.status = 'unverified'; }, /requires a confirmed/],
    [(c, d) => { d.availability.resources[0].url = 'javascript:void(0)'; }, /resources.*HTTP/],
    [(c, d) => { d.availability.resources.push(d.availability.resources[0]); }, /duplicate resource/],
    [c => { c.metrics[0].direction = 'unknown'; }, /direction/],
    [c => { c.metrics[0].id = 'all'; }, /slug/],
    [c => { c.metrics[0].evidence = null; }, /evidence/],
    [c => { c.metrics.push(c.metrics[0]); }, /duplicate metric id/],
  ]) {
    const copy = structuredClone(catalog);
    change(copy, find(copy));
    assert.match(validateCatalog(copy).join('\n'), expected);
  }
});
