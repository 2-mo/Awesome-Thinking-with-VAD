import { useLayoutEffect, useRef, useState } from "react";
import { atlas, clusterById, REPO } from "../atlas";
import type { PaperIndex } from "../atlas";
import { home } from "../location";
import { publicationVenue } from "../publication";
import { clearFilters } from "../search";
import type { SortOrder } from "../search";
import type { Reader, Saved } from "../useReader";
import { Empty, SaveButton } from "./controls";
import { FilterButton, FilterTags } from "./Filters";
import Preview from "./Preview";
import { Icon } from "./Icons";

export default function Library({ reader, store, source, results }: {
  reader: Reader; store: Saved; source: PaperIndex[]; results: PaperIndex[];
}) {
  const { state, update, openPaper, navigate, locate } = reader;
  const saved = state.view === "saved";
  const [find, setFind] = useState(!!state.q);
  const [download, setDownload] = useState<"ready" | "busy" | "error">("ready");
  const list = useRef<HTMLDivElement>(null);
  const count = results.filter(p => p.bibKey).length;
  const skip = results.length - count;
  const mapped = results.filter(p => p.mapped).length;
  const group = state.dataset && atlas.datasets.find(d => d.id === state.dataset);
  useLayoutEffect(() => { if (list.current) list.current.scrollTop = history.state?.scrollTop ?? 0; }, [
    state.q, state.sort, state.code, state.venue, state.year, state.task, state.cluster, state.dataset,
  ]);
  async function exportBib() {
    setDownload("busy");
    try {
      const { downloadBib } = await import("../references");
      downloadBib(results);
      setDownload("ready");
    } catch { setDownload("error"); }
  }
  if (saved && !source.length) return <Empty title="还没有收藏的论文">
    <button className="primary" onClick={() => navigate(home)}>浏览研究地图</button>
  </Empty>;

  return <section className="collection">
    <div className="collection-title">
      <h1>{saved ? "我的收藏" : group ? `${group.name} 相关论文` : "论文库"}</h1>
      <span aria-live="polite">{results.length} 篇</span>
      <div className="tools">
        <button type="button" className="icon-button" aria-expanded={find} aria-label="在论文中查找" title="在论文中查找"
          onClick={() => { if (find) update({ q: "" }); setFind(!find); }}><Icon name={find ? "close" : "search"} /></button>
        <FilterButton source={source} reader={reader} count={results.length} />
        <button type="button" className="tool" aria-label={`导出 ${count} 条 BibTeX`} onClick={exportBib} disabled={!count || download === "busy"}
          title={`下载当前列表中的 ${count} 条引用`}>
          <Icon name="export" /><span>{download === "busy" ? "导出中" : `BibTeX (${count})`}</span>
        </button>
      </div>
    </div>
    {find && <input type="search" className="quick-find" aria-label="查找论文" autoFocus
      value={state.q} placeholder="论文、作者、DOI 或数据集"
      onChange={event => update({ q: event.target.value })}
      onKeyDown={e => {
        if (e.nativeEvent.isComposing) return;
        if (e.key === "Enter" && results.length) openPaper(results[0].id);
        if (e.key === "Escape") { update({ q: "" }); setFind(false); }
      }} />}
    <div className="collection-options">
      <FilterTags reader={reader} />
      {!saved && mapped > 0 && <button type="button" className="text-action" onClick={() =>
        navigate({ ...state, sort: "recent", view: "map" })}><Icon name="map" size={16} />在图中看 {mapped} 篇</button>}
      {saved && <small>{store.temporary ? "当前浏览器仅能临时保存" : "收藏保存在此浏览器"}</small>}
      <select aria-label="排序" value={state.sort} onChange={e => update({ sort: e.target.value as SortOrder })}>
        <option value="recent">{state.q ? "相关度优先" : "最新发表在前"}</option>
        <option value="oldest">最早发表在前</option>
        <option value="name">名称 A–Z</option>
      </select>
    </div>
    {download === "error" && <p role="alert">下载失败。<a href={`${REPO}/blob/main/literature/references.bib`}>打开完整书目</a></p>}
    <div className="scroll-list" ref={list}>
      {!results.length && <Empty title="没有匹配的论文">
        <button type="button" className="primary" onClick={() => update(clearFilters)}>显示全部</button>
      </Empty>}
      {results.map(p => <article key={p.id} className="paper-row">
        <button type="button" className="row-main" onClick={() => openPaper(p.id, state.cluster)} aria-haspopup="dialog">
          <Preview key={p.id} paper={p} />
          <div className="row-meta">
            <i style={{ backgroundColor: clusterById.get(p.cluster)?.color }} />
            <strong>{p.shortTitle}</strong>
            <span>{publicationVenue(p.venue)} {p.year}</span>
            {(p.status === "accepted" || p.status === "pending") && <small>已录用</small>}
            {p.code && <Icon name="code" size={15} />}
          </div>
          <p>{p.mechanism}{p.provisional && "（按题名暂定）"}</p>
          <small lang="en">{p.title}</small>
        </button>
        <div className="row-tools">
          {p.mapped && <button type="button" className="icon-button" title="在图中定位"
            aria-label={`在图中定位 ${p.shortTitle}`} onClick={() => locate(p.id)}><Icon name="focus" /></button>}
          <SaveButton paper={p} store={store} />
        </div>
      </article>)}
    </div>
    <footer className="collection-footer">
      <span>{skip > 0 ? `${skip} 篇书目待补，未计入导出` : `文献更新于 ${atlas.updatedAt}`}</span>
      <a href={`${REPO}#conference-papers`} target="_blank" rel="noreferrer">按会议与期刊浏览 ↗</a>
    </footer>
  </section>;
}
