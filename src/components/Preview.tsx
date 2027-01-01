import { useEffect, useState } from "react";
import type { ReactNode } from "react";
import type { PaperIndex } from "../atlas";

// The index only contains URLs. Keep thumbnail loading outside Suspense to avoid
// a view transition taking pointer focus away from the first hovered station.
const previews = import.meta.glob<string>("../../assets/previews/*.webp", {
  eager: true, query: "?url&no-inline", import: "default",
});

export default function Preview({ paper, hover = false, eager = false, children }: {
  paper: PaperIndex; hover?: boolean; eager?: boolean; children?: ReactNode;
}) {
  const [ready, setReady] = useState(!hover);
  const [failed, fail] = useState(false);
  const src = previews[`../../assets/previews/${paper.id}.webp`];
  useEffect(() => {
    if (!hover || !src) return;
    const timer = window.setTimeout(() => setReady(true), 220);
    return () => window.clearTimeout(timer);
  }, [hover, src]);
  if (!src || !paper.illustrated || failed || !ready) return children ?? null;
  return <img className="figure-preview" src={src} alt="" decoding="async" loading={eager ? "eager" : "lazy"} onError={() => fail(true)} />;
}
