import { useLayoutEffect, useMemo, useRef, useState } from "react";
import type { KeyboardEvent } from "react";
import { atlas, clusterById, stationById, paperById } from "../atlas";
import type { PaperIndex } from "../atlas";
import { publicationVenue } from "../publication";
import MapLayer from "./MapLayer";
import { labelsFor, levelFor } from "./display-levels";
import Evolution from "./Evolution";
import type { EvolutionState } from "./Evolution";
import { useMapCamera } from "./useMapCamera";
import { clamp } from "./map-view";
import Preview from "./Preview";
import { Icon } from "./Icons";
import type { IconName } from "./Icons";
import "./research-map.css";

interface Props {
  papers: PaperIndex[];
  cluster: string;
  focus: string;
  reading: string;
  guide: boolean;
  onSelect: (id: string) => void;
  onReset: () => void;
  onBrowse: () => void;
  otherCount: number;
  timeline: EvolutionState;
}
const direction = (id: string) => clusterById.get(id)!;
const allStops = [...atlas.stations].sort((a, b) => a.x - b.x || a.y - b.y);
type MapControl = ReturnType<typeof useMapCamera>;

function YearRuler({ offset, k, width, yearLimit }: { offset: number; k: number; width: number; yearLimit?: number }) {
  return <div className="map-years" aria-hidden="true">
    {atlas.years.map(year => {
      const x = year.x * k + offset;
      const right = x + year.width * k;
      const left = Math.max(0, x), size = Math.min(width, right) - left;
      if (size <= 0) return null;
      return <div key={year.year} className="year-band" style={{ left, width: size, fontSize: size < 33 ? 10 : undefined, opacity: yearLimit && year.year > yearLimit ? .3 : 1 }}>
        {size >= 22 && <span>{year.year}</span>}
      </div>;
    })}
  </div>;
}

function Locator({ controls }: { controls: MapControl }) {
  const { camera, size, view } = controls;
  if (camera.k <= view.fit * 1.05) return null;
  const world = view.world;
  return <svg role="img" aria-label="当前视野在全图的位置" className="map-locator"
    viewBox={`0 0 ${atlas.width} ${atlas.height}`} onPointerDown={e => {
      const box = e.currentTarget.getBoundingClientRect();
      controls.centerAt({ x: (e.clientX - box.left) / box.width * world.width,
        y: (e.clientY - box.top) / box.height * atlas.height });
    }}>
    {atlas.lines.map(l => <path key={l.id} d={l.path} stroke={l.color} strokeWidth="53" fill="none" />)}
    <rect x={camera.x - size.width / (2 * camera.k)} y={camera.y - size.height / (2 * camera.k)}
      width={size.width / camera.k} height={size.height / camera.k} fill="var(--accent)" fillOpacity=".1"
      stroke="var(--ink)" strokeWidth="64" rx="65" />
  </svg>;
}

function MapTools({ controls, timeline }: { controls: MapControl; timeline: EvolutionState }) {
  const { camera, view } = controls;
  const tool = (icon: IconName, label: string, action: () => void, disabled = false) =>
    <button type="button" className="icon-button" title={label} aria-label={label} disabled={disabled}
      onClick={action}><Icon name={icon} /></button>;
  return <div className="map-tools">
    {!timeline.band && <Locator controls={controls} />}
    <div className="map-zoom">
      {tool("minus", "缩小", () => controls.zoom(.77), camera.k <= view.fit)}
      {tool("reset", "恢复初始视野", controls.reset)}
      {tool("plus", "放大", () => controls.zoom(1.3), camera.k >= .95)}
      {tool("fit", "查看全图", controls.overview)}
    </div>
  </div>;
}

export default function ResearchMap({ timeline, papers, cluster, focus: resting, reading, guide, onSelect, onReset, onBrowse, otherCount }: Props) {
  const focus = reading || resting;
  const [hover, setHover] = useState("");
  const [keyboard, setKeyboard] = useState("");
  const canvas = useRef<SVGSVGElement>(null);
  const visible = useMemo(() => new Map(papers.map(p => [p.id, p])), [papers]);
  const stations = useMemo(() => allStops.filter(s => visible.has(s.paperId)), [visible]);
  const controls = useMapCamera(stations, resting, guide, timeline.band, reading);
  const { camera, size, view, dragging } = controls;
  const { k } = camera, offset = view.offset(camera);
  const level = levelFor(atlas, k);
  const labels = useMemo(() => labelsFor(atlas, level), [level]);
  const layer = useRef<SVGGElement>(null);
  const last = useRef<{ x: number; y: number; k: number } | null>(null);
  const hovered = visible.get(hover || keyboard);
  const preview = dragging || (timeline.band && hovered && hovered.mapYear > timeline.band.year) ? undefined : hovered;
  const anchor = preview && stationById.get(preview.id);
  const focused = paperById.get(focus);
  const showImage = size.width > 650 && size.height >= 295;
  const px = anchor ? anchor.x * k + offset.x : 0, py = anchor ? anchor.y * k + offset.y : 0;
  const label = preview && labels.get(preview.id);
  const left = label ? label.x * k / level + offset.x : px;
  const right = left + (label?.width ?? 0) * k / level;
  const beside = Math.max(px + 16, right + 10);
  const noteX = beside + 282 <= size.width ? beside : Math.max(6, Math.min(left - 286, px - 292));
  const noteY = clamp(py - 84, 6, size.height - (preview?.illustrated ? 276 : 132));
  const reachable = timeline.band ? stations.filter(s => visible.get(s.paperId)!.mapYear <= timeline.band!.year) : stations;
  const tabId = keyboard && reachable.some(s => s.paperId === keyboard) ? keyboard
    : focus && reachable.some(s => s.paperId === focus) ? focus : reachable[0]?.paperId;
  // Move a single SVG group. A new pointer gesture cancels programmatic travel.
  useLayoutEffect(() => {
    const el = layer.current;
    if (!el) return;
    // Opening a paper also narrows the map. Travel from the last painted position,
    // not from an intermediate layout of the same update.
    const before = last.current;
    const painted = requestAnimationFrame(() => { last.current = { ...offset, k }; });
    const settle = () => cancelAnimationFrame(painted);
    if (!before || controls.gesture.current || matchMedia("(prefers-reduced-motion: reduce)").matches) return settle;
    if (Math.abs(before.x - offset.x) + Math.abs(before.y - offset.y) < 2 && before.k === k) return settle;
    const animation = el.animate?.([
      { transform: `translate(${before.x}px, ${before.y}px) scale(${before.k / level})` },
      { transform: `translate(${offset.x}px, ${offset.y}px) scale(${k / level})` },
    ], { duration: 390, easing: "cubic-bezier(.2,.72,.22,1)" });
    return () => { settle(); animation?.cancel(); };
  }, [offset.x, offset.y, level, k, controls.gesture]);

  const paperAt = (target: EventTarget | null) => target instanceof Element
    ? target.closest<SVGGElement>("[data-paper]")?.dataset.paper || "" : "";
  const handleKey = (event: KeyboardEvent<SVGSVGElement>) => {
    const id = paperAt(event.target);
    if (id && reachable.some(s => s.paperId === id) && (event.key === "Enter" || event.key === " ")) {
      event.preventDefault();
      onSelect(id);
    } else if (event.key === "+" || event.key === "=" || event.key === "-") {
      event.preventDefault();
      controls.zoom(event.key === "-" ? .77 : 1.3);
    } else if (event.key === "0") controls.overview();
    else if (event.key.startsWith("Arrow")) {
      event.preventDefault();
      const dx = event.key === "ArrowLeft" ? -1 : event.key === "ArrowRight" ? 1 : 0;
      const dy = event.key === "ArrowUp" ? -1 : event.key === "ArrowDown" ? 1 : 0;
      const current = stationById.get(tabId);
      if (event.shiftKey || !current) return controls.pan(120 * dx, 120 * dy);
      const inDirection = reachable.flatMap(s => {
        const x = s.x - current.x, y = s.y - current.y;
        const d = dx * x + dy * y;
        return d > 0 ? [{ id: s.paperId, distance: d + Math.abs(dy * x - dx * y) * 2 }] : [];
      }).sort((a, b) => a.distance - b.distance);
      const next = inDirection[0];
      if (next) canvas.current?.querySelector<SVGGElement>(`[data-paper="${next.id}"]`)?.focus({ preventScroll: true });
    }
  };

  return <div className="map-stage">
    <YearRuler yearLimit={timeline.band?.year} offset={offset.x} k={k} width={size.width} />
    <div className="map-viewport" ref={controls.panel}>
      <div className="year-columns" aria-hidden="true">{atlas.years.map(year =>
        <i key={year.year} style={{ width: year.width * k, transform: `translateX(${year.x * k + offset.x}px)` }} />)}</div>
      {size.width > 0 && <svg className={`research-map-canvas${dragging ? " dragging" : ""}`}
        ref={canvas} width="100%" height="100%" aria-label="研究线路图，方向键切换论文，回车查看，按加减键缩放"
        {...controls.handlers} onKeyDown={handleKey}
        onPointerMove={e => {
          controls.handlers.onPointerMove(e);
          // A stationary cursor can land on an unrelated station after a jump.
          if (e.pointerType === "mouse") setHover(e.buttons ? "" : paperAt(e.target));
        }}
        onPointerOut={e => { if (paperAt(e.relatedTarget) !== hover) setHover(""); }}
        onPointerLeave={() => setHover("")}
        onBlur={() => setKeyboard("")}
        onFocus={e => {
          const id = paperAt(e.target);
          if (id && (e.target as Element).matches(":focus-visible")) {
            setKeyboard(id);
            controls.reveal(stationById.get(id)!);
          }
        }}
        onClick={e => {
          const id = paperAt(e.target);
          if (!id || (e.detail && controls.moved.current)) return;
          setHover("");
          onSelect(id);
        }}
        onDoubleClick={e => {
          const b = e.currentTarget.getBoundingClientRect();
          controls.zoom(1.7, { x: e.clientX - b.left, y: e.clientY - b.top });
        }}>
        <g ref={layer} transform={`translate(${offset.x} ${offset.y}) scale(${k / level})`}>
          <MapLayer labels={labels} stations={stations} visible={visible} focus={focus} tabId={tabId} guide={guide}
            cluster={cluster} level={level} preview={preview} band={timeline.band} />
        </g>
      </svg>}
      {preview && anchor && <div className="station-note" role="tooltip" style={{
        left: showImage ? noteX : clamp(px, Math.min(148, size.width / 2), Math.max(size.width - 148, size.width / 2)),
        top: showImage ? noteY : clamp(py, 0, size.height),
        transform: showImage ? undefined : py > 145 ? "translate(-50%,calc(-100% - 18px))" : "translate(-50%,18px)",
        borderTopColor: direction(preview.cluster).color,
      }}>
        <div><strong>{preview.shortTitle}</strong><span>{publicationVenue(preview.venue)} {preview.year}</span></div>
        {showImage && <Preview key={preview.id} paper={preview} hover />}
        <p>{preview.mechanism}</p>
        <small>{preview.methods.map(id => direction(id).name).join(" · ")}</small>
      </div>}
      {!papers.length && <div className="map-empty" role="status">
        <strong>{otherCount ? `另有 ${otherCount} 篇收录在论文库中` : "当前条件下没有站点"}</strong>
        {otherCount > 0 && <button className="primary" onClick={onBrowse}>查看论文</button>}
        <button className="text-action" onClick={onReset}>恢复全部线路</button>
      </div>}
    </div>
    {focused && <button type="button" className="mobile-figure"
      aria-label={`查看论文 ${focused.shortTitle}`} onClick={() => onSelect(focused.id)}>
      <Preview key={focused.id} paper={focused}>
        <span>{publicationVenue(focused.venue)} {focused.year}</span>
        <strong lang="en">{focused.title}</strong>
      </Preview>
    </button>}
    <div className="map-foot">
      <div className="station-key">
        <span><i className="round" />方法</span><span><i />数据与基准</span><span><i className="hybrid" />两者兼有</span>
      </div>
      <Evolution timeline={timeline} />
      <MapTools controls={controls} timeline={timeline} />
    </div>
  </div>;
}
