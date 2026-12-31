import "./metric-guide.css";
import { useLayoutEffect, useRef } from "react";
import { REPO } from "../atlas";
import { datasets, metrics } from "../content";
import { home } from "../location";
import { rankings } from "../metric-example";
import type { Reader } from "../useReader";
import { Icon } from "./Icons";
import { DatasetLink } from "./DatasetEvaluation";

const groups = [...new Set(metrics.map(m => m.group))].map(group => ({
  group, items: metrics.filter(m => m.group === group),
}));
const related = new Map(metrics.map(m => [m.id,
  datasets.filter(d => d.evaluation?.rows?.some(row => row.metrics.includes(m.id))),
]));

function RankingExample() {
  return <figure className="rank-example">
    <figcaption>
      <h2>相同的 AUC，不同的 AP</h2>
      <p>10 帧按异常分数从高到低排列，深色为异常帧。</p>
      <p>16 对异常帧与正常帧中，两组都排对了 12 对。第一组把异常帧排在首位，AP 更高。</p>
    </figcaption>
    <table>
      <thead><tr><th scope="col">排名 1 → 10</th><th scope="col">ROC-AUC</th><th scope="col">AP</th></tr></thead>
      <tbody>{rankings.map(({ frames, positiveRanks, auc, ap }) =>
        <tr key={ap}>
          <th scope="row">
            <span className="rank-label">异常帧排第 {positiveRanks.join("、")} 位</span>
            <div className="rank-frames" aria-hidden="true">
              {frames.map((hit, i) => <span key={i} className={hit ? "hit" : ""}>{hit ? i + 1 : ""}</span>)}
            </div>
          </th>
          <td>{auc * 100}%</td><td>{(ap * 100).toFixed(1)}%</td>
        </tr>)}
      </tbody>
    </table>
  </figure>;
}

export default function MetricGuide({ reader }: { reader: Reader }) {
  const selected = reader.state.metric;
  const origin = history.state?.metricOrigin;
  const list = useRef<HTMLDivElement>(null);
  function jump(id: string) {
    const el = document.getElementById(`metric-${id}`);
    el?.scrollIntoView({ block: "start" });
    el?.focus({ preventScroll: true });
  }
  useLayoutEffect(() => {
    if (history.state?.scrollTop && list.current) list.current.scrollTop = history.state.scrollTop;
    else if (selected !== "all") jump(selected);
    else list.current?.scrollTo({ top: 0 });
  }, [selected]);
  return <section className="collection metric-guide">
    <div className="collection-title">
      <h1>评估指标</h1><span>{metrics.length} 项</span>
      <div className="tools">
        <button type="button" className="text-action" onClick={() => origin
          ? history.back() : reader.navigate({ ...home, view: "datasets" })}><Icon name="left" size={16} />{origin === "paper" ? "返回论文" : "数据集"}</button>
      </div>
    </div>
    <nav className="dataset-groups metric-groups" aria-label="按任务跳转">
      {groups.map(({ group, items }) => <button type="button" key={group} onClick={() => jump(items[0].id)}>
        {group}
      </button>)}
    </nav>
    <div className="scroll-list" ref={list}>
      <RankingExample />
      {groups.map(({ group, items }) => <section className="metric-section" key={group}>
        <h2>{group}</h2>
        {items.map(m => <article key={m.id} id={`metric-${m.id}`} tabIndex={-1}
          className={`metric-row${selected === m.id ? " highlighted" : ""}`}>
          <h3>{m.name} <span aria-label={m.direction === "higher" ? "越高越好" : "越低越好"}>
            {m.direction === "higher" ? "↑" : "↓"}</span></h3>
          <div>
            <p>{m.meaning}</p>
            <p className="metric-note">{m.caveat}</p>
            <div className="metric-used">
              {related.get(m.id)?.map(d => <DatasetLink key={d.id} reader={reader} resource={d.id}>{d.name}</DatasetLink>)}
              <a className="metric-source" target="_blank" rel="noreferrer" href={m.evidence.url}>{m.evidence.note} ↗</a>
            </div>
          </div>
        </article>)}
      </section>)}
    </div>
    <footer className="collection-footer"><span>↑ 越高越好　↓ 越低越好</span>
      <a target="_blank" rel="noreferrer" href={`${REPO}/blob/main/literature/metrics.md`}>指标文档 ↗</a></footer>
  </section>;
}
