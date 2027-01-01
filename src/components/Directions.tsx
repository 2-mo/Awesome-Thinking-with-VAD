import type { CSSProperties } from "react";
import { atlas, clusterById } from "../atlas";
import type { PaperIndex } from "../atlas";

const shortName: Record<string, string> = {
  alignment: "表征对齐", synthesis: "异常构造", understanding: "时序记忆", evidence: "主动观察",
  evaluation: "任务评测", reasoning: "结构推理", explanation: "异常判据",
};
const kinds = { method: "方法", resource: "数据或基准", hybrid: "方法与数据" };

// The station shapes and route colors carry the same meaning as on the map.
export function StationMark({ paper }: { paper: PaperIndex }) {
  const color = clusterById.get(paper.cluster)?.color;
  return <svg className="station-mark" width="14" height="14" viewBox="0 0 14 14" role="img" aria-label={kinds[paper.kind]}>
    <rect x="1.5" y="1.5" width="11" height="11" rx={paper.kind === "method" ? 5.5 : 1.5} fill="white" stroke={color} strokeWidth="2.4" />
    {paper.kind === "hybrid" && <circle cx="7" cy="7" r="2" fill={color} />}
  </svg>;
}

export default function Directions({ value, all, onAll, onSelect, counts }: {
  value: string; all: boolean; onAll: () => void; onSelect: (id: string) => void; counts?: Map<string, number>;
}) {
  return <div className="directions" role="group" aria-label="按线路浏览">
    <button type="button" aria-pressed={all} onClick={onAll}>全部</button>
    {atlas.clusters.map(c => <button key={c.id} type="button" title={c.name} aria-pressed={value === c.id}
      aria-label={counts ? `${c.name}，${counts.get(c.id) ?? 0} 篇` : c.name}
      style={{ "--route": c.color } as CSSProperties} disabled={!!counts && !counts.get(c.id) && value !== c.id}
      onClick={() => onSelect(value === c.id ? "" : c.id)}>
      <svg width="23" height="12" viewBox="0 0 23 12" aria-hidden="true">
        <path d={c.branchOf ? "M1 10h6l8-8h7" : "M1 6h21"} strokeLinecap="round" fill="none" stroke={c.color} strokeWidth="2.7" />
        {!c.branchOf && <circle cx="11.5" cy="6" r="3.6" fill="white" stroke={c.color} strokeWidth="2.4" />}
      </svg><span className="full-name">{c.name}</span><span className="short-name">{shortName[c.id] ?? c.name}</span>
      {counts && <small>{counts.get(c.id) ?? 0}</small>}
    </button>)}
  </div>;
}
