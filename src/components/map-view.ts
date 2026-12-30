import type { Atlas } from "../build-atlas.ts";
import type { Box, Point, Station } from "./publication-layout.ts";

export type Camera = Point & { k: number };
export type Size = { width: number; height: number };
export const clamp = (n: number, min: number, max: number) => Math.min(max, Math.max(min, n));
export const center = (box: Box) => ({ x: box.x + box.width / 2, y: box.y + box.height / 2 });
export const distance = (a: Point, b: Point) => Math.hypot(a.x - b.x, a.y - b.y);

// The year ruler is fixed to the viewport. Reserve the rest for the actual routes.
export function boundsFor(stations: Station[]): Box {
  const left = Math.min(...stations.map(s => Math.min(s.label.x, s.x - 20)));
  const top = Math.min(...stations.map(s => Math.min(s.label.y, s.y - 20)));
  return { x: left, y: top,
    width: Math.max(...stations.map(s => Math.max(s.label.x + s.label.width, s.x + 20))) - left,
    height: Math.max(...stations.map(s => Math.max(s.label.y + s.label.height, s.y + 20))) - top,
  };
}

// For a phone-sized viewport, look for a readable window into the newer work.
// Avoid cutting a name in half, favoring a mix of routes and transfer stations.
export function readingWindow(stations: Station[], world: Box, size: Size, focus?: Station): Camera {
  let best = focus ? { x: focus.x, y: focus.y, k: .35 } : { ...center(world), k: .35 };
  let bestScore = -Infinity;
  const boxes = stations.map(s => ({
    left: Math.min(s.x - 14, s.label.x), right: Math.max(s.x + 14, s.label.x + s.label.width),
    top: Math.min(s.platforms[0].y - 14, s.label.y),
    bottom: Math.max(s.platforms.at(-1)!.y + 14, s.label.y + s.label.height),
    weight: s.lineIds.length * 1.6 - .6,
  }));
  for (const k of [.35, .33, .31, .37, .30, .32, .34]) {
    const w = size.width / k, h = size.height / k;
    const leftLimit = focus ? focus.x - w * .26 : world.width * .45;
    const rightLimit = focus ? focus.x + w * .26 : world.width - w / 2 + 35 / k;
    for (let x = leftLimit; x <= rightLimit; x += 24) {
      const left = x - w / 2, right = x + w / 2;
      const strip = boxes.filter(b => b.right >= left && b.left <= right);
      const range = focus ? h * .16 : Math.max(0, world.height - h) / 2 + 32 / k;
      const midY = focus?.y ?? center(world).y;
      for (let y = midY - range; y <= midY + range; y += 27) {
        const top = y - h / 2, bottom = y + h / 2;
        const bias = focus ? -Math.hypot((x - focus.x) / w, (y - focus.y) / h) * 6 : x / world.width * 5;
        let score = bias - Math.abs(.35 - k) * 30;
        for (const b of strip) {
          if (b.bottom < top || b.top > bottom) continue;
          if (b.left < left + 4 || b.right > right - 4 || b.top < top + 4 || b.bottom > bottom - 4) score -= focus ? 6 : 48;
          else score += b.weight;
        }
        if (score > bestScore) { bestScore = score; best = { x, y, k }; }
      }
    }
  }
  return best;
}

export function projection(atlas: Pick<Atlas, "width" | "stations">, size: Size) {
  const bounds = boundsFor(atlas.stations);
  const world = { ...bounds, x: 0, width: atlas.width };
  const mid = center(world);
  const viewport = { x: size.width / 2, y: size.height / 2 };
  const fit = Math.max(.01, Math.min((size.width - 28) / world.width, (size.height - 48) / world.height));
  // Overview names can extend beyond the print bounds at compact zoom levels.
  const overview = { ...mid, y: mid.y - (fit < .15 ? 6 / fit : 0), k: fit };
  const limit = (value: Camera): Camera => {
    const k = clamp(value.k, fit, Math.max(.95, fit));
    // Let zoomed-in readers center even an edge station, but never lose the map.
    const dx = Math.max(0, world.width / 2 - (viewport.x - Math.min(110, viewport.x * .5)) / k);
    const dy = Math.max(0, world.height / 2 - (viewport.y - Math.min(90, viewport.y * .5)) / k);
    return { k, x: clamp(value.x, mid.x - dx, mid.x + dx), y: clamp(value.y, mid.y - dy, mid.y + dy) };
  };
  const frame = (stations: Station[], target?: Station) => {
    if (target) {
      if (size.width < 970 && stations.length < atlas.stations.length && stations.includes(target)) {
        return limit(readingWindow(stations, world, size, target));
      }
      return limit({ x: target.x, y: target.y, k: .4 });
    }
    if (!stations.length || stations.length === atlas.stations.length) {
      if (fit >= .125 || (size.width >= 965 && fit >= .095)) return overview;
      // Start smaller displays at reading size. The navigator keeps the entire network in reach.
      return limit(readingWindow(atlas.stations, world, size));
    }
    const box = boundsFor(stations);
    const k = Math.min((size.width - 86) / box.width, (size.height - 84) / box.height, .42);
    if (k < .14 && fit < .12) {
      const latest = stations.reduce((a, b) => a.x > b.x ? a : b);
      return limit({ x: latest.x, y: latest.y, k: .35 });
    }
    return limit({ ...center(box), k });
  };
  // On narrow screens follow the active year, keeping all tracks in view.
  const followYear = (band: Pick<Box, "x" | "width">) => {
    const k = Math.min((size.width - 22) / band.width, (size.height - 52) / world.height, .22);
    if (fit >= .125 || k <= fit * 1.08) return overview;
    const half = size.width / (2 * k);
    const x = clamp(band.x + band.width - half + 14 / k, half - 12 / k, world.width - half + 12 / k);
    return limit({ x, y: mid.y, k });
  };
  // Transform between world and client pixels around the gesture's focal point.
  const zoomAt = (cam: Camera, factor: number, from = viewport, to = from) => {
    const k = clamp(cam.k * factor, fit, Math.max(.95, fit));
    if (k === fit && factor < 1) return overview;
    return limit({ k,
      x: cam.x + (from.x - viewport.x) / cam.k - (to.x - viewport.x) / k,
      y: cam.y + (from.y - viewport.y) / cam.k - (to.y - viewport.y) / k,
    });
  };
  const offset = (cam: Camera) => ({ x: viewport.x - cam.x * cam.k, y: viewport.y - cam.y * cam.k });
  return { world, overview, fit, followYear, frame, limit, zoomAt, offset };
}
