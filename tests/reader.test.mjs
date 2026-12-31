import assert from 'node:assert/strict';
import { readFile, readdir, stat } from 'node:fs/promises';
import test from 'node:test';
import { readCatalog } from '../scripts/catalog.mjs';
import { buildAtlas, buildNotes } from '../src/build-atlas.ts';
import { labelsFor, levelFor } from '../src/components/display-levels.ts';
import { projection } from '../src/components/map-view.ts';
import { adjacentPapers } from '../src/components/paper-navigation.ts';
import { home, readLocation, resumeReading, routeSearch } from '../src/location.ts';
import { isMapPaper, publicationVenue } from '../src/publication.ts';
import { buildSearchIndex, clearFilters, searchPapers } from '../src/search.ts';

const catalog = await readCatalog();
const atlas = buildAtlas(catalog);
const notes = buildNotes(catalog);
const byId = new Map(atlas.papers.map(p => [p.id, p]));
const index = buildSearchIndex(atlas);
const select = (filters, sort) => searchPapers(atlas.papers, { ...clearFilters, ...filters }, index, sort);
const ids = papers => papers.map(p => p.id).sort();

test('the library and its evidence cover the complete catalog, independently of map selection', () => {
  assert.deepEqual(ids(select({})), ids(catalog.papers));
  assert.deepEqual(ids(notes.papers), ids(catalog.papers));
  assert.deepEqual(atlas.stations.map(s => s.paperId).sort(), ids(catalog.papers.filter(isMapPaper)));
  assert.deepEqual(notes.extensions, catalog.relations.filter(r => r.type === 'extends'));
  for (const p of catalog.papers) {
    const note = notes.papers.find(n => n.id === p.id);
    assert.deepEqual(note.figure, p.figure);
    assert.equal(note.links.paper, p.links.paper);
    for (const source of [...p.sources, ...p.citation.sources]) {
      assert.ok(note.sources.some(s => s.url === source.url && s.note === source.note), p.id);
    }
    assert.ok(select({ q: p.shortTitle }).some(r => r.id === p.id), p.shortTitle);
  }
});

test('previews resolve to credited figures and the reader variants reduce transfer size', async () => {
  const base = new URL('../assets/previews/', import.meta.url);
  const figures = new Map(catalog.papers.filter(p => p.figure).map(p => [p.id, p.figure]));
  for (const dir of ['', 'reader/']) {
    const files = (await readdir(new URL(dir, base))).filter(name => name.endsWith('.webp'));
    assert.ok(files.length > 0);
    for (const file of files) {
      const figure = figures.get(file.slice(0, -5));
      assert.ok(figure?.credit && figure?.sourceUrl, file);
      const image = await readFile(new URL(dir + file, base));
      assert.equal(image.toString('ascii', 0, 4), 'RIFF');
      assert.equal(image.toString('ascii', 8, 12), 'WEBP');
      assert.equal(image.readUInt32LE(4) + 8, image.length);
      if (dir) {
        const original = await stat(new URL('../' + figure.src, import.meta.url));
        assert.ok(image.length < original.size * .75, file);
      }
    }
  }
});

test('only verified bibliography entries are offered for copy and download', async () => {
  const bib = await readFile(new URL('../literature/references.bib', import.meta.url), 'utf8');
  const keys = [...bib.matchAll(/^@\w+\{([^,]+),/gm)].map(match => match[1]).sort();
  assert.deepEqual(atlas.papers.flatMap(p => p.bibKey ? [p.bibKey] : []).sort(), keys);
  for (const p of atlas.papers) assert.equal(!p.bibKey, p.status === 'pending', p.id);
});

test('the library resolves aliases, combinations and links between papers and datasets', () => {
  for (const q of ['Anom-π', 'anom pi', 'AnomPi', '2607.00622']) assert.equal(select({ q })[0].id, 'anom-pi');
  assert.equal(select({ q: 'A2Seek' })[0].id, 'a2seek');
  for (const d of atlas.datasets) {
    assert.deepEqual(ids(select({ dataset: d.id })), ids(catalog.papers.filter(p => p.datasetIds.includes(d.id))));
  }
  const expected = catalog.papers.filter(p => p.year === 2026 && publicationVenue(p.venue) === 'NeurIPS' && p.links.code);
  assert.deepEqual(ids(select({ venue: 'NeurIPS', code: true, year: '2026' })), ids(expected));
  assert.ok(select({}, 'recent').every((p, i, a) => i === 0 || a[i-1].year >= p.year));
  assert.ok(select({}, 'oldest').every((p, i, a) => i === 0 || a[i-1].year <= p.year));
});

test('date filters use the publication record independently of the placement year', () => {
  for (const [id, year, mapYear] of [['anomalycraft', 2027, 2026], ['promptvad', 2026, 2025]]) {
    assert.equal(byId.get(id).mapYear, mapYear);
    assert.ok(select({ year: String(year) }).some(p => p.id === id));
    assert.ok(!select({ year: String(mapYear) }).some(p => p.id === id));
  }
  const years = atlas.years.map(y => y.year);
  for (const s of atlas.stations) assert.ok(years.includes(byId.get(s.paperId).mapYear));
});

test('old links and new reading states round trip and ignore invalid IDs', () => {
  const parse = q => readLocation(q, atlas);
  assert.equal(routeSearch(home), '');
  assert.deepEqual(parse('?view=unknown&paper=unknown&focus=abc&year=0000&cluster=other'), home);
  assert.equal(parse('?venue=NeurIPS+Datasets+and+Benchmarks').venue, 'NeurIPS');
  for (const state of [
    { q: 'Anom-π', cluster: 'evidence', paper: 'anom-pi', line: 'reasoning', year: '2026', venue: 'ICML' },
    { view: 'papers', dataset: 'ucf-crime', sort: 'oldest', code: true },
    { view: 'datasets', task: '异常检测', resource: 'ucf-crime', availability: 'available' },
    { view: 'datasets', availability: 'gated', resource: 'expert-ad' },
    { view: 'datasets', metric: 'all' },
    ...catalog.metrics.map(m => ({ view: 'datasets', metric: m.id })),
    { view: 'saved', sort: 'name' }, { focus: 'vadclip' },
  ]) assert.deepEqual(parse(routeSearch({ ...home, ...state })), { ...home, ...state });
  assert.equal(parse('?view=datasets&metric=invalid&resource=a2seek-data').resource, 'a2seek-data');
  assert.equal(parse('?view=datasets&metric=invalid').metric, '');
  assert.equal(parse('?view=datasets&metric=ap&resource=a2seek-data').resource, '');
  assert.equal(parse('?view=papers&metric=ap').metric, '');
  assert.equal(resumeReading(parse('?paper=anom-pi'), 'anom-pi', atlas).focus, 'anom-pi');
  assert.equal(resumeReading(parse('?paper=anom-pi&cluster=evidence'), 'anom-pi', atlas).focus, '');
});

test('every guide follows the curated sequence and resumes at the most recent step', () => {
  for (const g of atlas.guides) {
    const state = readLocation(`?guide=${g.id}&focus=missing`, atlas);
    assert.equal(state.focus, g.steps[0].paperId);
    const route = g.steps.map(s => s.paperId);
    for (const [i, id] of route.entries()) {
      assert.ok(byId.get(id)?.mapped, id);
      const resumed = resumeReading(state, id, atlas);
      assert.equal(readLocation(routeSearch(resumed), atlas).focus, id);
      assert.deepEqual(adjacentPapers({ paperRoutes: [route] }, id), {
        previous: i ? [route[i - 1]] : [], next: route.slice(i + 1, i + 2),
      });
    }
  }
});

test('screen labels are disjoint at every zoom level and complete at desktop scale', () => {
  for (const k of [...atlas.levels.map(l => l.scale), .3, .4, .9]) {
    assert.equal(levelFor(atlas, k), k);
    const labels = labelsFor(atlas, k);
    if (k >= .125) assert.equal(labels.size, atlas.stations.length, `zoom ${k}`);
    const placed = [];
    for (const [id, a] of labels) {
      assert.ok(a.width > 0 && a.height > 0 && Number.isFinite(a.x + a.y));
      for (const [other, b] of placed) {
        assert.ok(a.x + a.width <= b.x || b.x + b.width <= a.x || a.y + a.height <= b.y || b.y + b.height <= a.y,
          `${id} overlaps ${other} at zoom ${k}`);
      }
      placed.push([id, a]);
    }
  }
});

test('pinch and wheel zoom preserve the world point under the fingers', () => {
  const view = projection(atlas, { width: 1369, height: 522 });
  const at = (camera, p) => {
    const offset = view.offset(camera);
    return { x: (p.x - offset.x) / camera.k, y: (p.y - offset.y) / camera.k };
  };
  const a = { x: 586, y: 237 }, b = { x: 635, y: 266 };
  for (const to of [a, b]) {
    const start = view.overview, end = view.zoomAt(start, 2.2, a, to);
    const before = at(start, a), after = at(end, to);
    assert.ok(Math.hypot(before.x - after.x, before.y - after.y) < 1e-8);
    assert.deepEqual(view.zoomAt(end, .01, to), view.overview);
  }
});

test('small screens start on readable labels and keep the active year in reach', () => {
  for (const size of [{ width: 292, height: 161 }, { width: 362, height: 408 }, { width: 384, height: 477 }]) {
    const view = projection(atlas, size);
    const camera = view.frame(atlas.stations);
    assert.ok(camera.k >= .3);
    const offset = view.offset(camera);
    assert.ok(atlas.stations.some(s => {
      const x = s.x * camera.k + offset.x, y = s.y * camera.k + offset.y;
      return x > 0 && y > 0 && x < size.width && y < size.height;
    }));
    for (const band of atlas.years) {
      const year = view.followYear(band);
      const center = (band.x + band.width / 2) * year.k + view.offset(year).x;
      assert.ok(center >= 0 && center <= size.width, `${band.year} outside viewport`);
    }
  }
});
