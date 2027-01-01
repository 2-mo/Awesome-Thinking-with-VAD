import { useEffect, useEffectEvent, useLayoutEffect, useMemo, useRef, useState } from "react";
import type { PointerEvent as ReactPointerEvent } from "react";
import { atlas, stationById } from "../atlas";
import type { Box, Point, Station } from "./publication-layout";
import { distance, projection } from "./map-view";
import type { Camera } from "./map-view";

const position = (element: Element, event: MouseEvent | ReactPointerEvent) => {
  const box = element.getBoundingClientRect();
  return { x: event.clientX - box.left, y: event.clientY - box.top };
};
const midpoint = (a: Point, b: Point) => ({ x: (a.x + b.x) / 2, y: (a.y + b.y) / 2 });

export function useMapCamera(stations: Station[], focus: string, guide: boolean, band?: Pick<Box, "x" | "width">, reading = "") {
  const panel = useRef<HTMLDivElement>(null);
  const [size, resize] = useState({ width: 0, height: 0 });
  useLayoutEffect(() => {
    const el = panel.current!;
    const measure = () => {
      const width = el.clientWidth, height = el.clientHeight;
      resize(old => old.width === width && old.height === height ? old : { width, height });
    };
    measure();
    const observer = new ResizeObserver(measure);
    observer.observe(el);
    return () => observer.disconnect();
  }, [!!focus, guide, !!reading]);
  const view = useMemo(() => projection(atlas, size), [size]);
  const target = stationById.get(focus);
  const frame = useMemo(() => {
    if (!size.width || !size.height) return view.overview;
    if (reading) return view.frame(atlas.stations, stationById.get(reading));
    if (band) return view.followYear(band);
    if (guide && size.width >= 850 && stations.length > 1) return view.frame(stations);
    return view.frame(stations, target);
  }, [view, stations, target, guide, band, size, reading]);

  // A paper open beside the map has its own camera. Closing it restores the reader's view.
  const [held, setHeld] = useState<Camera | null>(null);
  const [visit, setVisit] = useState<{ id: string; camera: Camera | null }>({ id: "", camera: null });
  const manual = !reading ? held : visit.id === reading ? visit.camera : null;
  const setManual = (camera: Camera | null) => reading ? setVisit({ id: reading, camera }) : setHeld(camera);
  const camera = manual ? view.limit(manual) : frame;
  const gesture = useRef(false);
  const queue = useRef<Camera | null>(null);
  const raf = useRef(0);
  const interrupt = () => {
    cancelAnimationFrame(raf.current);
    raf.current = 0;
    queue.current = null;
    gesture.current = false;
  };
  useLayoutEffect(() => {
    setHeld(null);
    return interrupt;
  }, [focus, stations, guide, band]);
  useLayoutEffect(() => interrupt, [reading]);
  const go = (value: Camera | null) => { interrupt(); setManual(value); };
  const points = useRef(new Map<number, Point>());
  const [dragging, setDragging] = useState(false);
  const moved = useRef(false);
  // Coalesce high-frequency trackpad and pinch events before committing a frame.
  const update = (change: (value: Camera) => Camera) => {
    queue.current = change(queue.current ?? camera);
    if (!raf.current) raf.current = requestAnimationFrame(() => {
      raf.current = 0;
      gesture.current = true;
      setManual(queue.current);
      queue.current = null;
    });
  };

  const wheel = useEffectEvent((e: WheelEvent) => {
    const el = panel.current!;
    if (!e.deltaX && !e.deltaY) return;
    e.preventDefault();
    const anchor = position(el, e);
    const delta = e.deltaMode === 1 ? e.deltaY * 14 : e.deltaY;
    if (!e.ctrlKey && (e.shiftKey || Math.abs(e.deltaX) > Math.abs(delta))) {
      const horizontal = e.shiftKey ? delta || e.deltaX : e.deltaX;
      update(c => view.limit({ ...c, x: c.x + horizontal / c.k }));
    } else {
      const factor = Math.exp(-Math.sign(delta) * Math.min(.5, Math.abs(delta) * (e.ctrlKey ? .01 : .0028)));
      update(c => view.zoomAt(c, factor, anchor));
    }
  });
  useEffect(() => {
    const el = panel.current!;
    el.addEventListener("wheel", wheel, { passive: false });
    return () => el.removeEventListener("wheel", wheel);
  }, []);

  const down = (e: ReactPointerEvent<SVGSVGElement>) => {
    if (e.button !== 0 || points.current.size === 2) return;
    (e.target as Element).setPointerCapture(e.pointerId);
    const pointer = position(e.currentTarget, e);
    moved.current = points.current.size !== 0;
    points.current.set(e.pointerId, pointer);
  };
  const move = (e: ReactPointerEvent<SVGSVGElement>) => {
    const pointers = points.current;
    const a = pointers.get(e.pointerId);
    if (!a) return;
    const b = position(e.currentTarget, e);
    if (!moved.current && distance(a, b) < 5) return;
    moved.current = true;
    setDragging(true);
    const other = [...pointers.entries()].find(([id]) => id !== e.pointerId)?.[1];
    pointers.set(e.pointerId, b);
    if (other) {
      const factor = distance(b, other) / Math.max(1, distance(a, other));
      update(c => view.zoomAt(c, factor, midpoint(a, other), midpoint(b, other)));
    } else update(c => view.zoomAt(c, 1, a, b));
  };
  const up = (e: ReactPointerEvent<SVGSVGElement>) => {
    points.current.delete(e.pointerId);
    if (!points.current.size) setDragging(false);
  };

  const reveal = (s: Station) => {
    const dx = Math.abs(s.x - camera.x) * camera.k, dy = Math.abs(s.y - camera.y) * camera.k;
    if (dx > size.width / 2 - 50 || dy > size.height / 2 - 36) {
      go(view.limit({ x: s.x, y: s.y, k: camera.k }));
    }
  };
  return {
    panel, camera, view, size, moved, dragging, reveal, gesture,
    overview: () => go(view.overview),
    reset: () => go(null),
    centerAt: (point: Point) => go(view.limit({ ...point, k: Math.max(.32, camera.k) })),
    zoom: (factor: number, anchor?: Point) => go(view.zoomAt(camera, factor, anchor)),
    pan: (x: number, y: number) => go(view.limit({ ...camera, x: camera.x + x / camera.k, y: camera.y + y / camera.k })),
    handlers: { onPointerDown: down, onPointerMove: move, onPointerUp: up, onPointerCancel: up, onLostPointerCapture: up },
  };
}
