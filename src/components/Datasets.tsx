import { useLayoutEffect, useRef } from "react";
import { atlas, REPO } from "../atlas";
import { datasets, availability, datasetKinds, updatedAt } from "../content";
import type { DatasetCard } from "../content";
import { home } from "../location";
import { publicationVenue } from "../publication";
import type { Reader } from "../useReader";
import { Icon } from "./Icons";
import { Empty } from "./controls";
import { AccessLinks, DatasetEvaluation, DatasetLink } from "./DatasetEvaluation";
import MetricGuide from "./MetricGuide";

const groups = ["异常检测", "理解与推理", "异常检索"];
const groupFor = (d: DatasetCard) => d.tasks.includes("异常检索") ? groups[2]
  : d.tasks.some(t => ["异常解释", "异常推理", "视频问答", "基准评测"].includes(t)) ? groups[1] : groups[0];
const related = new Map(datasets.map(d => [d.id, atlas.papers.filter(p => p.datasetIds.includes(d.id))]));

export default function Datasets({ reader }: { reader: Reader }) {
  return reader.state.metric ? <MetricGuide reader={reader} /> : <DatasetList reader={reader} />;
}

function DatasetList({ reader }: { reader: Reader }) {
  const { state, update, navigate } = reader;
  const resources = datasets.filter(d =>
    (!state.task || groupFor(d) === state.task) &&
    (!state.availability || (d.availability?.status ?? "unverified") === state.availability));
  const list = useRef<HTMLDivElement>(null);
  useLayoutEffect(() => {
    const container = list.current;
    if (!container) return;
    if (history.state?.scrollTop) container.scrollTop = history.state.scrollTop;
    else if (state.resource) {
      const card = document.getElementById(`data-${state.resource}`);
      if (card) {
        const alignStart = container.dataset.filters === undefined || card.offsetHeight > container.clientHeight;
        card.scrollIntoView({ block: alignStart ? "start" : "nearest" });
      }
    } else if (container.dataset.filters !== state.task + state.availability) container.scrollTop = 0;
    container.dataset.filters = state.task + state.availability;
  }, [state.task, state.availability, state.resource]);
  return <section className="collection dataset-collection">
    <div className="collection-title">
      <h1>数据集与评测</h1><span aria-live="polite">{resources.length} 项</span>
      <div className="tools">
        <select aria-label="开放状态" value={state.availability} onChange={e => update({ availability: e.target.value, resource: "" })}>
          <option value="">全部状态</option>
          {Object.entries(availability).map(([k, v]) => <option key={k} value={k}>{v}</option>)}
        </select>
      </div>
    </div>
    <div className="dataset-groups">
      {["", ...groups].map(g => <button type="button" key={g} aria-pressed={state.task === g}
        onClick={() => update({ task: g, resource: "" })}>{g || "全部"}<small>{
          datasets.filter(d => (!g || groupFor(d) === g) &&
            (!state.availability || (d.availability?.status ?? "unverified") === state.availability)).length}</small></button>)}
      <DatasetLink className="metrics-entry" reader={reader} metric="all"><Icon name="book" size={16} />评估指标</DatasetLink>
    </div>
    <div className="scroll-list" ref={list}>
      {!resources.length && <Empty title="这个分类下没有匹配的资源">
        <button type="button" className="primary" onClick={() => update({ task: "", availability: "" })}>显示全部</button>
      </Empty>}
      {resources.map(d => {
        const open = d.id === state.resource;
        const papers = related.get(d.id)!;
        const status = d.availability?.status ?? "unverified";
        return <article className="dataset-row" key={d.id} id={`data-${d.id}`}>
          <button type="button" className="row-main" aria-expanded={open} onClick={() => update({ resource: open ? "" : d.id })}>
            <div className="row-meta">
              <strong>{d.name}</strong><span title={d.venue}>{publicationVenue(d.venue)} {d.year}</span>
              <small className={`access-${status}`}>{availability[status]}</small>
              <Icon name="down" />
            </div>
            <p>{d.description}</p>
          </button>
          <div className="dataset-quick">
            <AccessLinks data={d} />
            {!!papers.length && <button type="button" className="text-action"
              onClick={() => navigate({ ...home, view: "papers", dataset: d.id })}>相关论文 {papers.length} <Icon name="arrow" size={14} /></button>}
          </div>
          {open && <div className="dataset-details">
            <DatasetEvaluation data={d} reader={reader} />
            <dl className="facts">
              <div><dt>标注</dt><dd>{d.annotations.join(" · ")}</dd></div>
              <div><dt>评测协议</dt><dd>{d.protocol}</dd></div>
              {d.composition && <div><dt>{datasetKinds[d.composition.kind]}</dt><dd>{d.composition.note}</dd></div>}
              {d.usageNote && <div><dt>使用说明</dt><dd>{d.usageNote}</dd></div>}
              {d.availability && <div><dt>资源获取</dt><dd>{d.availability.note} <a target="_blank" rel="noreferrer"
                href={d.availability.evidence.url}>{d.availability.verifiedAt} 核验 ↗</a></dd></div>}
            </dl>
            <div className="dataset-quick">
              {d.availability?.resources && <a href={d.links.website} target="_blank" rel="noreferrer">项目入口 ↗</a>}
              {d.links.paper && d.links.paper !== d.links.website && <a href={d.links.paper} target="_blank" rel="noreferrer">原论文 ↗</a>}
              <a href={`${REPO}/blob/main/literature/benchmarks.md#dataset-${d.id}`} target="_blank" rel="noreferrer">完整资料与来源 ↗</a>
            </div>
          </div>}
        </article>;
      })}
    </div>
    <footer className="collection-footer"><span>资料更新于 {updatedAt ?? atlas.updatedAt}</span>
      <a target="_blank" rel="noreferrer" href={`${REPO}/blob/main/literature/benchmarks.md`}>图文索引 ↗</a></footer>
  </section>;
}
