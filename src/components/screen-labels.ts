import type { PaperIndex } from "../build-atlas.ts";
import { stationName } from "./publication-layout.ts";
import type { Box, Point, Station } from "./publication-layout.ts";
import { mapTextWidth } from "./map-typography.ts";
import { clamp } from "./map-view.ts";

export type ScreenLabel = Box & { fontSize: number; venue: boolean; fit?: boolean };
const overlaps = (a: Box, b: Box, gap = 1) =>
  a.x < b.x + b.width + gap && a.x + a.width + gap > b.x &&
  a.y < b.y + b.height + gap && a.y + a.height + gap > b.y;

// Use pixel-sized names in the overview. Always keep the station and its hit target,
// even if the name needs to wait for more space at the next zoom level.
export function screenLabels(atlas: { lines: { tracks: Point[][] }[]; stations: Station[]; width: number },
  visible: Map<string, PaperIndex>, scale: number) {
  const labels = new Map<string, ScreenLabel>();
  const stops = atlas.stations.filter(s => visible.has(s.paperId));
  const fontSize = clamp(scale * 64, 9.9, 12);
  const height = fontSize + 2;
  const rails = atlas.lines.flatMap(l => l.tracks.flatMap(track => track.slice(1).map((b, i) => {
    const a = track[i];
    return { x: Math.min(a.x, b.x) * scale - 1, y: Math.min(a.y, b.y) * scale - 1,
      width: Math.abs(a.x - b.x) * scale + 2, height: Math.abs(a.y - b.y) * scale + 2,
      diagonal: a.x !== b.x && a.y !== b.y, sign: Math.sign((b.y - a.y) * (b.x - a.x)),
      originX: a.x * scale, originY: a.y * scale };
  })));
  // Every rail is horizontal, vertical or at 45 degrees.
  const clear = (box: Box) => !rails.some(r => overlaps(box, r, 2) && (!r.diagonal ||
    Math.abs(box.y + box.height / 2 - r.originY - r.sign * (box.x + box.width / 2 - r.originX))
      < (box.width + box.height) / 2 + 4));
  const occupied: Box[] = atlas.stations.map(s => ({
    x: s.x * scale - 4.3, y: s.platforms[0].y * scale - 4.3,
    width: 8.6, height: (s.platforms.at(-1)!.y - s.platforms[0].y) * scale + 8.6,
  }));
  function choices(s: Station) {
    const paper = visible.get(s.paperId)!;
    const natural = mapTextWidth(stationName(paper), fontSize) - 6;
    const cx = s.x * scale, above = s.label.y < s.y;
    const options: (ScreenLabel & { score: number })[] = [];
    for (const [extra, ratio] of [[0, 1], [0, .89], [4, 1], [0, .8], [9, .92], [16, .96], [21, .9], [17, .8], [26, .86]]) {
      const width = Math.ceil(natural * ratio + 2);
      const shift = width / 2 - 2;
      const offsets = [0, (s.label.x + s.label.width / 2 - s.x) * scale, -5, 5, -10, 10, -shift * .65, shift * .65, -shift, shift];
      for (const top of [above, !above]) {
        const y = top ? s.platforms[0].y * scale - 7 - height - extra : s.platforms.at(-1)!.y * scale + 7 + extra;
        for (const dx of offsets) {
          const x = cx + dx - width / 2;
          const box = { x, y, width, height, fontSize, venue: false, fit: ratio < 1 };
          if (x < -8 || x + width > atlas.width * scale + 8 || !clear(box)) continue;
          if (occupied.some(b => overlaps(box, b))) continue;
          const drift = Math.abs(dx);
          const wrongSide = top !== above;
          const score = (wrongSide ? 5 : 0) + drift * .68 + extra + (1 - ratio) * 58;
          options.push({ ...box, score });
        }
      }
    }
    return options.sort((a, b) => a.score - b.score);
  }
  // Protect transfers and constrained names first. Stable ordering keeps panning still.
  const candidates = stops.map(s => ({ s, options: choices(s) }));
  candidates.sort((a, b) => a.options.length - b.options.length || b.s.lineIds.length - a.s.lineIds.length);
  const byId = new Map(candidates.map(c => [c.s.paperId, c.options]));
  const place = (id: string, depth: number, moving: string[]): boolean => {
    const choices = byId.get(id)!;
    const nearby = [...labels].filter(([other]) => other !== id);
    const vacant = choices.find(box => !nearby.some(([, b]) => overlaps(box, b)));
    if (vacant) {
      labels.set(id, vacant);
      return true;
    }
    if (depth === 0) return false;
    // A constrained neighbor may need a space taken by a more flexible label.
    const tried = new Set<string>();
    for (const box of choices) {
      const blockers = nearby.filter(([, b]) => overlaps(box, b));
      if (blockers.length !== 1) continue;
      const [other] = blockers[0];
      const key = other + Math.round(box.x / 5) + "," + Math.round(box.y / 5);
      if (moving.includes(other) || tried.has(key)) continue;
      tried.add(key);
      const prev = labels.get(id);
      labels.set(id, box);
      if (place(other, depth - 1, [...moving, id])) return true;
      if (prev) labels.set(id, prev);
      else labels.delete(id);
    }
    return false;
  };
  for (const { s } of candidates) place(s.paperId, scale >= .125 ? 2 : 0, []);
  return labels;
}
