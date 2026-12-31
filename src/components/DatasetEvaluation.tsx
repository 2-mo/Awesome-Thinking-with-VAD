import type { ReactNode } from "react";
import { metricById } from "../content";
import type { DatasetCard } from "../content";
import { home, routeSearch } from "../location";
import type { Reader } from "../useReader";
import { Icon } from "./Icons";
import "./dataset-evaluation.css";

// Keep deep links usable with the browser's copy, new-tab and Back actions.
export function DatasetLink({ reader, metric = "", resource = "", className, children }: {
  reader: Reader; metric?: string; resource?: string; className?: string; children: ReactNode;
}) {
  const next = { ...home, view: "datasets" as const, metric, resource };
  return <a href={routeSearch(next)} className={className} onClick={e => {
    if (e.metaKey || e.ctrlKey || e.shiftKey || e.altKey) return;
    e.preventDefault();
    reader.navigate(next);
  }}>{children}</a>;
}

export function AccessLinks({ data: d, includeProject = false }: { data: DatasetCard; includeProject?: boolean }) {
  const files = d.availability?.resources;
  const website = d.links.website;
  const label = website.startsWith("https://huggingface.co/") ? "Hugging Face"
    : website === d.links.paper ? "原论文" : "项目入口";
  return <>
    {files?.map(r => <a key={r.url} href={r.url} target="_blank" rel="noreferrer">
      {r.label} <Icon name="external" size={14} /></a>)}
    {(!files || includeProject) && <a href={website} target="_blank" rel="noreferrer">
      {label} <Icon name="external" size={14} /></a>}
  </>;
}

export function DatasetEvaluation({ data: d, reader }: { data: DatasetCard; reader: Reader }) {
  const e = d.evaluation;
  if (!e) return null;
  return <section className="evaluation" aria-label={`${d.name} 评测${e.role ? "用途" : "指标"}`}>
    <div className="evaluation-head">
      <strong>{e.role ? "资源用途" : "评估指标"}</strong>
      <div className="evaluation-links">
        {e.sources.map(s => <a key={s.url} href={s.url} target="_blank" rel="noreferrer">{s.note} ↗</a>)}
      </div>
    </div>
    {e.role || <dl>{e.rows?.map(row => <div key={row.metrics.join("-")} className="evaluation-row">
      <dt>{row.metrics.map(id => {
        const metric = metricById.get(id)!;
        return <DatasetLink key={id} reader={reader} metric={id}>
          {metric.name} <span aria-label={metric.direction === "higher" ? "越高越好" : "越低越好"}>
            {metric.direction === "higher" ? "↑" : "↓"}</span>
        </DatasetLink>;
      })}</dt>
      <dd>{row.note}</dd>
    </div>)}</dl>}
  </section>;
}
