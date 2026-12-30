import { memo } from "react";
import { atlas, clusterById } from "../atlas";
import type { PaperIndex } from "../atlas";
import { publicationVenue } from "../publication";
import { isInterchangeStation, stationName } from "./publication-layout";
import type { Station } from "./publication-layout";
import type { ScreenLabel } from "./screen-labels";
import { clamp } from "./map-view";
import type { EvolutionState } from "./Evolution";

const kinds = { method: "方法", resource: "数据或基准", hybrid: "方法与数据" };
const direction = (id: string) => clusterById.get(id)!;

type Props = {
  labels: Map<string, ScreenLabel>;
  stations: Station[];
  visible: Map<string, PaperIndex>;
  focus: string; cluster: string; guide: boolean;
  tabId: string; level: number; preview?: PaperIndex;
  band: EvolutionState["band"];
};

// Pointer movement updates the viewport transform. The static vector tree only
// reconciles on a level, selection or focus change.
export default memo(function MapLayer({ labels, stations, visible, focus, cluster, guide, tabId, level: k, preview, band }: Props) {
  const active = preview ? preview.methods.join(" ") : guide
    ? [...new Set([...visible.values()].flatMap(p => p.methods))].join(" ") : cluster;
  return <>
    <Rails active={active} cluster={cluster} k={k} band={band} />
    {atlas.stations.filter(s => !visible.has(s.paperId)).map(s =>
      <circle key={s.paperId} cx={s.x * k} cy={s.y * k} r="2.6" fill="white" stroke="#bac7c8" />)}
    {stations.map(s => {
      const paper = visible.get(s.paperId)!;
      const current = paper.id === focus || preview?.id === paper.id;
      const label = labels.get(paper.id);
      const future = !!band && paper.mapYear > band.year;
      const faded = preview && !current && !paper.methods.some(id => preview.methods.includes(id));
      return <g role="button" key={paper.id} data-paper={paper.id} data-contribution={paper.kind}
        className={`map-stop${current ? " selected" : ""}${future ? " future" : faded ? " faded" : ""}`}
        aria-label={`${paper.shortTitle}，${paper.venue} ${paper.year}，${kinds[paper.kind]}，${paper.mechanism}`}
        aria-haspopup="dialog" tabIndex={paper.id === tabId && !future ? 0 : -1}
        aria-hidden={future || undefined} transform={`translate(${s.x * k} ${s.y * k})`}>
        {label && <Name label={label} paper={paper} stop={s} k={k} />}
        <Marker stop={s} active={current} k={k} paper={paper} />
      </g>;
    })}
  </>;
});

function Rails({ active, cluster, k, band }: Pick<Props, "band" | "cluster"> & { active: string; k: number }) {
  const lines = new Set(active.split(" ").filter(Boolean));
  for (const id of [...lines]) {
    const parent = direction(id).branchOf;
    if (parent) lines.add(parent);
  }
  const width = clamp(k * 10, 1.9, 5);
  return <g transform={`scale(${k})`} className="map-rails" fill="none" strokeLinecap="round" strokeLinejoin="round">
    {band && <>
      <defs><clipPath id="evolution-clip">
        <rect width={atlas.width} height={atlas.height} className="time-window"
          style={{ transform: `scaleX(${(band.x + band.width) / atlas.width})` }} />
      </clipPath></defs>
      {atlas.lines.map(l => <path key={l.id} d={l.path} stroke={l.color} opacity=".1" strokeWidth={width / k} />)}
    </>}
    <g clipPath={band ? "url(#evolution-clip)" : undefined}>
      {atlas.lines.map(l => {
        const dim = lines.size && !lines.has(l.id);
        return <g key={l.id} data-line={l.id} opacity={dim ? .12 : 1}>
          <path d={l.path} stroke="var(--paper)" strokeWidth={(width + 2) / k} />
          <path d={l.path} stroke={l.color} strokeWidth={(width + (lines.size && !dim ? .8 : 0)) / k} />
          {cluster === l.id && <path className="trace" d={l.path} stroke="white" pathLength={1} strokeWidth={1.5 / k} />}
        </g>;
      })}
    </g>
  </g>;
}


const Marker = memo(function Marker({ stop: s, active, k, paper }: {
  stop: Station; active: boolean; k: number; paper: PaperIndex;
}) {
  const color = direction(s.lineId).color;
  const transfer = isInterchangeStation(s);
  const compact = k < .1;
  const r = compact ? 2.2 : transfer ? clamp(k * 10, 2.8, 7) : clamp(k * 13, 3.65, 8);
  const y1 = (s.platforms[0].y - s.y) * k, y2 = (s.platforms.at(-1)!.y - s.y) * k;
  return <>
    {active && <circle className="focus-pulse" r={r + 8} opacity=".21" fill={color} />}
    {transfer && <path d={`M0 ${y1}V${y2}`} stroke="#274146" strokeWidth="3" />}
    {(transfer ? s.platforms : [s]).map(p => <g key={p.lineId} transform={`translate(0 ${(p.y - s.y) * k})`}>
      <rect x={-r} y={-r} width={2 * r} height={2 * r} rx={paper.kind === "method" ? r : r * .16}
        strokeWidth={compact ? 1.2 : transfer ? 1.4 : 2} stroke={transfer ? "#274146" : color}
        fill={active && !transfer && paper.kind === "method" ? color : "white"} />
      {(paper.kind === "hybrid" || transfer && paper.kind === "method") &&
        <circle r={r * .48} fill={direction(p.lineId).color} />}
    </g>)}
    {compact ? <rect x="-4" y={y1 - 4} width="8" height={y2 - y1 + 8} fill="transparent" />
      : <rect x="-11" y={y1 - 11} width="22" height={y2 - y1 + 22} fill="transparent" />}
  </>;
});

const Name = memo(function Name({ label, paper, stop, k }: { label: ScreenLabel; paper: PaperIndex; stop: Station; k: number }) {
  const x = label.x - stop.x * k, y = label.y - stop.y * k;
  const { width, height, fontSize, venue } = label;
  const above = y < 0;
  const gap = above ? -y - height : y;
  const start = (above ? stop.platforms[0].y - stop.y : stop.platforms.at(-1)!.y - stop.y) * k;
  const drift = x + width / 2;
  const end = clamp(drift, -Math.min(12, gap), Math.min(12, gap));
  const line = `M0 ${start} L${end} ${above ? y + height : y}`;
  return <>
    <path d={line} stroke="transparent" strokeWidth={gap - Math.abs(start) > 17 ? 3 : 14} />
    {!venue && (gap - Math.abs(start) > 9 || Math.abs(drift) > 15) &&
      <path d={line} stroke="#86979a" strokeWidth=".85" />}
    <g transform={`translate(${x} ${y})`}>
    <rect className="map-name-back" width={width} height={height} rx="3" fill="transparent" />
    <text className="map-name" x={width / 2} y={venue ? fontSize : fontSize * .92}
      fontSize={fontSize} textLength={label.fit ? width - 2 : undefined} lengthAdjust="spacingAndGlyphs" textAnchor="middle">{stationName(paper)}</text>
    {venue && <text className="map-venue" x={width / 2} y={fontSize * 1.9}
      fontSize={fontSize * .74} textAnchor="middle" fontStyle={paper.publication === "preprint" ? "italic" : undefined}>
      {publicationVenue(paper.venue)}
    </text>}
    </g>
  </>;
});
