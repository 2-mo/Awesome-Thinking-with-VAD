import type { Atlas } from "../build-atlas";
import type { Station } from "./publication-layout";
import type { ScreenLabel } from "./screen-labels";

// Zooming moves one vector layer. A change of level is the only gesture that
// needs to lay out the labels again. At reading size, use the original artwork.
export function levelFor(atlas: Pick<Atlas, "levels">, k: number) {
  if (k >= .3) return Math.floor(k * 10) / 10;
  return [...atlas.levels].reverse().find(level => level.scale <= k)?.scale ?? atlas.levels[0].scale;
}

export function labelsFor(atlas: Pick<Atlas, "levels" | "stations">, k: number) {
  const level = atlas.levels.find(item => item.scale === k);
  const labels = new Map<string, ScreenLabel>();
  atlas.stations.forEach((s: Station, i) => {
    if (!level) {
      const { x, y, width, height } = s.label;
      labels.set(s.paperId, { x: x * k, y: y * k, width: width * k, height: height * k,
        fontSize: Math.min(19, k * 40), venue: true });
      return;
    }
    const pos = level.positions[i];
    if (!pos) return;
    labels.set(s.paperId, { x: s.x * k + pos[0], y: s.y * k + pos[1],
      width: Math.abs(pos[2]), height: level.font + 2, fit: pos[2] < 0, fontSize: level.font, venue: false });
  });
  return labels;
}
