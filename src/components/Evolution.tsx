import { useEffect, useState } from "react";
import { atlas } from "../atlas";
import { Icon } from "./Icons";

const last = atlas.years.length - 1;

export function useEvolution(enabled: boolean, paused: boolean) {
  const [step, setStep] = useState(-1);
  const [playing, setPlaying] = useState(false);
  const stop = () => { setStep(-1); setPlaying(false); };
  useEffect(() => { if (!enabled) stop(); }, [enabled]);
  useEffect(() => {
    if (paused || !playing) return;
    const timer = window.setTimeout(() => {
      if (step === last) stop();
      else setStep(step + 1);
    }, step === 0 ? 1350 : 2300);
    return () => window.clearTimeout(timer);
  }, [playing, paused, step]);
  useEffect(() => {
    if (!playing) return;
    const hide = () => { if (document.hidden) setPlaying(false); };
    document.addEventListener("visibilitychange", hide);
    return () => document.removeEventListener("visibilitychange", hide);
  }, [playing]);
  return {
    enabled, band: enabled ? atlas.years[step] : undefined, step, playing, stop,
    toggle: () => {
      if (step === -1 || step === last && !playing) setStep(0);
      setPlaying(!playing);
    },
    seek: (value: number) => { setStep(value); setPlaying(false); },
  };
}
export type EvolutionState = ReturnType<typeof useEvolution>;

export default function Evolution({ timeline }: { timeline: EvolutionState }) {
  if (!timeline.enabled) return null;
  const { band, playing, toggle, step, seek, stop } = timeline;
  const label = playing ? "暂停" : band ? "继续播放" : "播放研究演进";
  return <div className={`evolution${band ? " playing" : ""}`}>
    <button type="button" className="play" onClick={toggle} aria-label={label} title={label}>
      <Icon name={playing ? "pause" : "play"} size={14} fill />
      {!band && <span>时间演进</span>}
    </button>
    {band && <>
      <input type="range" min="0" max={last} step="1" value={step} aria-label="地图年份" aria-valuetext={String(band.year)}
        onChange={e => seek(+e.target.value)} />
      <strong>{band.year}</strong>
      <button type="button" className="icon-button" title="结束播放" aria-label="结束播放" onClick={stop}>
        <Icon name="close" size={16} />
      </button>
    </>}
  </div>;
}
