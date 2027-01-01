import "./paper-reader.css";
import { useEffect, useEffectEvent, useLayoutEffect, useRef } from "react";
import { clusterById, paperById, REPO } from "../atlas";
import type { PaperIndex } from "../atlas";
import notes from "virtual:vad-notes";
import { availability, datasets as resources, datasetKinds } from "../content";
import { home, routeSearch } from "../location";
import { reference } from "../references";

import type { Reader, Saved } from "../useReader";
import PaperFigure from "./PaperFigure";
import PaperNavigation from "./PaperNavigation";
import { CopyButton, SaveButton } from "./controls";
import { Icon } from "./Icons";
import { AccessLinks, DatasetEvaluation, DatasetLink } from "./DatasetEvaluation";

const comparisonLabels = {
  outputs: "输出与评测对象", training: "训练与适配", inference: "运行设置",
  futureFrames: "未来帧访问", evaluation: "验证方式",
};
const contribution = { method: "方法", resource: "数据或基准", hybrid: "方法与数据" };
const versions = { published: "正式发表", accepted: "已录用", pending: "已录用，书目待补", preprint: "预印本" };

function Evidence({ paper, reader }: { paper: (typeof notes.papers)[number]; reader: Reader }) {
  const datasets = resources.filter(d => paper.datasetIds.includes(d.id));
  return <>
    {paper.comparison && <details><summary>方法设置与评测</summary>
      <dl className="facts">{Object.entries(comparisonLabels).map(([key, label]) => {
        const fact = paper.comparison?.[key as keyof typeof comparisonLabels];
        return fact && <div key={key}><dt>{label}</dt><dd>
          <a href={fact.evidence.url} title={fact.evidence.note} target="_blank" rel="noreferrer">{fact.values.join(" · ")}</a>
        </dd></div>;
      })}</dl>
    </details>}
    {!!datasets.length && <details><summary>数据与评测资源 · {datasets.length}</summary>
      {datasets.map(d => <div key={d.id}>
        <h4><DatasetLink reader={reader} resource={d.id}>{d.name} →</DatasetLink></h4>
        <div className="dataset-quick"><AccessLinks data={d} includeProject /></div>
        <DatasetEvaluation data={d} reader={reader} />
        {d.composition && <p>{datasetKinds[d.composition.kind]} · {d.composition.note}</p>}
        {d.availability && <p><a href={d.availability.evidence.url} target="_blank" rel="noreferrer">{availability[d.availability.status]}</a> · {d.availability.note}</p>}
        <p>{d.protocol}</p>
      </div>)}
    </details>}
    <details><summary>阅读关注与来源</summary>
      <p>{paper.takeaway}</p>
      <p>{paper.limitation}</p>
      <ul>{paper.sources.map((source, i) => <li key={i}><a href={source.url} target="_blank" rel="noreferrer">{source.note}</a></li>)}</ul>
      <p>核验日期 {paper.verifiedAt}</p>
    </details>
  </>;
}

export default function PaperReader({ reader, store, paper, docked }: {
  reader: Reader; store: Saved; paper: PaperIndex; docked: boolean;
}) {
  const dialog = useRef<HTMLDialogElement>(null);
  const position = useRef(0);
  const { closePaper, openPaper, locate } = reader;
  const content = notes.papers.find(p => p.id === paper.id)!;
  const { links, citation } = content;
  const bib = reference(paper);
  const permalink = new URL(location.pathname + routeSearch({ ...home, view: paper.mapped ? "map" : "papers", paper: paper.id }), location.origin);
  const extensions = notes.extensions.filter(r => r.target === paper.id || r.source === paper.id);
  useLayoutEffect(() => {
    const el = dialog.current!;
    if (docked) el.show();
    else el.showModal();
    el.scrollTop = position.current;
    return () => { position.current = el.scrollTop; el.close(); };
  }, [docked]);
  // Modal dialogs handle Escape natively.
  const dismiss = useEffectEvent((e: KeyboardEvent) => {
    if (docked && e.key === "Escape" && !e.defaultPrevented) closePaper();
  });
  useEffect(() => {
    const handle = (e: KeyboardEvent) => dismiss(e);
    document.addEventListener("keydown", handle);
    return () => document.removeEventListener("keydown", handle);
  }, []);
  useLayoutEffect(() => {
    const el = dialog.current!;
    const saved = history.state?.reading;
    if (saved?.id === paper.id) {
      el.querySelectorAll("details").forEach((section, i) => { section.open = !!saved.expanded?.[i]; });
      el.scrollTop = saved.top;
      const link = Array.from(el.querySelectorAll("a")).find(a => a.getAttribute("href") === saved.link);
      if (link) {
        link.focus({ preventScroll: true });
        return;
      }
    }
    el.scrollTop = 0;
    el.querySelector("h2")?.focus({ preventScroll: true });
  }, [paper]);
  return <dialog className={`paper-dialog${docked ? " docked" : ""}`} ref={dialog} aria-labelledby="paper-title"
    onCancel={e => { e.preventDefault(); closePaper(); }}
    onClick={e => { if (e.target === e.currentTarget) closePaper(); }}>
    <div className="reader-inner">
      <div className="reader-bar">
        <span>{contribution[paper.kind]} · {paper.venue} {paper.year}</span>
        <SaveButton store={store} paper={paper} />
        <CopyButton text={permalink.href} label="复制论文页链接" icon="link" simple />
        <button type="button" className="icon-button" aria-label="关闭论文详情" onClick={closePaper}><Icon name="close" size={22} /></button>
      </div>
      <article className="reader-text" key={paper.id}>
        <h2 id="paper-title" tabIndex={-1}>{paper.shortTitle}</h2>
        <p className="full-title" lang="en">{paper.title}</p>
        <div className="paper-links">
          <a className="primary" href={links.paper} target="_blank" rel="noreferrer">读原文 <Icon name="external" size={15} /></a>
          {links.code && <a className="tool" target="_blank" rel="noreferrer" href={links.code}><Icon name="code" />代码</a>}
          {links.project && <a className="tool" href={links.project} target="_blank" rel="noreferrer">项目 <Icon name="external" size={15} /></a>}
          {bib && <CopyButton text={bib} label="复制 BibTeX" />}
          {paper.mapped && reader.state.view !== "map" && <button type="button" className="tool" onClick={() => locate(paper.id)}>
            <Icon name="focus" />图中定位</button>}
        </div>
        {(paper.provisional || citation.version === "pending") && <p className="notice">
          {paper.provisional && "方法按题名暂定，细节待正文核验。"}{citation.version === "pending" && citation.note}
        </p>}
        {citation.version === "preprint" && paper.venue !== "arXiv" &&
          <p className="notice">当前 BibTeX 引用 {citation.year} 年预印本，正式出版书目待补。</p>}
        {paper.mapped && paper.mapYear !== paper.year && <p className="notice">
          图中年份 {paper.mapYear} · 发表年份 {paper.year}
        </p>}
        <section className="paper-summary" style={{ borderColor: clusterById.get(paper.cluster)?.color }}>
          <h3>{paper.mechanism}</h3>
          <p>{paper.summary}</p>
        </section>
        <PaperNavigation reader={reader} paper={paper} />
        {extensions.map(r => {
          const later = r.target === paper.id;
          const linked = paperById.get(later ? r.source : r.target)!;
          return <div className="extension" key={r.id}>
            {later ? "后续扩展" : "原始工作"}
            <button type="button" className="text-action" onClick={() => openPaper(linked.id)}>{linked.shortTitle}</button>
            <a href={r.evidence.url} target="_blank" rel="noreferrer" title={r.evidence.note}>作者说明 ↗</a>
          </div>;
        })}
        {content.figure && <PaperFigure id={paper.id} figure={content.figure} />}
        <details><summary>作者与引用信息 · {versions[citation.version]}</summary>
          {citation.version === "pending" ? <p>{citation.note}</p> : <>
            <p>{paper.authors?.join("；")}</p>
            {paper.doi && <a target="_blank" rel="noreferrer" href={`https://doi.org/${paper.doi}`}>{paper.doi}</a>}
            {bib && <pre>{bib}</pre>}
          </>}
          <a target="_blank" rel="noreferrer" href={`${REPO}/blob/main/literature/citations.md#cite-${paper.id}`}>引用记录与版本来源 ↗</a>
        </details>
        <Evidence paper={content} reader={reader} />
      </article>
    </div>
  </dialog>;
}
