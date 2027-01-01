import { Fragment, useEffect, useLayoutEffect, useMemo, useRef, useState } from "react";
import { atlas, clusterById, REPO, searchIndex } from "../atlas";
import type { PaperIndex } from "../atlas";
import { home } from "../location";
import { publicationVenue } from "../publication";
import { clearFilters, keywords, matches } from "../search";
import type { SortOrder } from "../search";
import type { Reader, Saved } from "../useReader";
import { DOCKED } from "../useMedia";
import { Empty, SaveButton } from "./controls";
import Directions, { StationMark } from "./Directions";
import { FilterButton, FilterTags } from "./Filters";
import Preview from "./Preview";
import { Icon } from "./Icons";

export default function Library({ reader, store, source, results }: {
  reader: Reader; store: Saved; source: PaperIndex[]; results: PaperIndex[];
}) {
  const { state, update, openPaper, navigate, locate } = reader;
  const saved = state.view === "saved";
  const [download, setDownload] = useState<"ready" | "busy" | "error">("ready");
  const list = useRef<HTMLDivElement>(null);
  const count = results.filter(p => p.bibKey).length;
  const skip = results.length - count;
  const mapped = results.filter(p => p.mapped).length;
  const group = state.dataset && atlas.datasets.find(d => d.id === state.dataset);
  const counts = useMemo(() => {
    const words = keywords(state.q), index = searchIndex(state.q);
    const total = new Map<string, number>();
    for (const p of source) if (matches(p, { ...state, cluster: "" }, words, index)) {
      for (const id of p.methods) total.set(id, (total.get(id) ?? 0) + 1);
    }
    return total;
  }, [source, state]);
  // Name and relevance order do not follow the years.
  const byYear = state.sort === "oldest" || state.sort === "recent" && !state.q;
  const perYear = useMemo(() => {
    const total = new Map<number, number>();
    for (const p of results) total.set(p.year, (total.get(p.year) ?? 0) + 1);
    return total;
  }, [results]);
  useLayoutEffect(() => { if (list.current) list.current.scrollTop = history.state?.scrollTop ?? 0; }, [
    state.q, state.sort, state.code, state.venue, state.year, state.task, state.cluster, state.dataset,
  ]);
  // Follow the reader while it moves along a route beside the list.
  useEffect(() => {
    if (state.paper && matchMedia(DOCKED).matches) {
      list.current?.querySelector(".paper-row.current")?.scrollIntoView({ block: "nearest" });
    }
  }, [state.paper]);
  async function exportBib() {
    setDownload("busy");
    try {
      const { downloadBib } = await import("../references");
      downloadBib(results);
      setDownload("ready");
    } catch { setDownload("error"); }
  }
  if (saved && !source.length) return <Empty title="还没有收藏的论文">
    <p>在论文库或论文详情中点击书签，论文会保存在此浏览器。</p>
    <div className="empty-actions">
      <button className="primary" onClick={() => navigate({ ...home, view: "papers" })}>浏览论文库</button>
      <button className="tool" onClick={() => navigate(home)}>打开研究地图</button>
    </div>
  </Empty>;

  return <section className="collection">
    <div className="collection-title">
      <h1>{saved ? "我的收藏" : group ? `${group.name} 相关论文` : "论文库"}</h1>
      <span aria-live="polite">{results.length} 篇</span>
      <div className="tools">
        {!saved && mapped > 0 && <button type="button" className="tool" onClick={() =>
          navigate({ ...state, sort: "recent", view: "map", paper: "" })}><Icon name="map" size={16} /><span>在图中看 {mapped} 篇</span></button>}
        <button type="button" className="tool" aria-label={`导出 ${count} 条 BibTeX`} onClick={exportBib} disabled={!count || download === "busy"}
          title={`下载当前列表中的 ${count} 条引用`}>
          <Icon name="export" /><span>{download === "busy" ? "导出中" : `BibTeX (${count})`}</span>
        </button>
      </div>
    </div>
    <div className="collection-options">
      <div className="finder"><label><Icon name="search" size={17} />
        <input type="search" aria-label="查找论文" value={state.q} placeholder="搜索论文、作者、DOI 或数据集"
          onChange={event => update({ q: event.target.value })}
          onKeyDown={e => {
            if (e.nativeEvent.isComposing) return;
            if (e.key === "Enter" && results.length) openPaper(results[0].id);
            if (e.key === "Escape") {
              e.preventDefault();
              e.stopPropagation();
              if (state.q) update({ q: "" }); else e.currentTarget.blur();
            }
          }} /><kbd aria-hidden="true">/</kbd></label></div>
      <FilterButton source={source} reader={reader} count={results.length} />
      <select aria-label="排序" value={state.sort} onChange={e => update({ sort: e.target.value as SortOrder })}>
        <option value="recent">{state.q ? "相关度优先" : "最新在前"}</option>
        <option value="oldest">最早在前</option>
        <option value="name">名称 A–Z</option>
      </select>
    </div>
    <Directions value={state.cluster} all={!state.cluster} counts={counts}
      onAll={() => update({ cluster: "" })} onSelect={cluster => update({ cluster })} />
    <div className="current-tags"><FilterTags reader={reader} /></div>
    {download === "error" && <p role="alert">下载失败。<a href={`${REPO}/blob/main/literature/references.bib`}>打开完整书目</a></p>}
    <div className="scroll-list" ref={list}>
      {!results.length && <Empty title="没有匹配的论文">
        <button type="button" className="primary" onClick={() => update(clearFilters)}>显示全部</button>
      </Empty>}
      {results.map((p, i) => <Fragment key={p.id}>
        {byYear && p.year !== results[i - 1]?.year && <h2 className="year-heading">{p.year}<span>{perYear.get(p.year)} 篇</span></h2>}
      <article className={`paper-row${state.paper === p.id ? " current" : ""}`}>
        <button type="button" className="row-main" onClick={() => openPaper(p.id, state.cluster)} aria-haspopup="dialog">
          <Preview key={p.id} paper={p} eager={i < 6} />
          <div className="row-meta">
            <StationMark paper={p} />
            <strong>{p.shortTitle}</strong>
            <span>{publicationVenue(p.venue)} {p.year}</span>
            {(p.status === "accepted" || p.status === "pending") && <small>已录用</small>}
            {p.code && <Icon name="code" size={15} />}
            <span className="row-routes">{p.methods.map(id => <span key={id}>
              <i style={{ backgroundColor: clusterById.get(id)?.color }} />{clusterById.get(id)?.name}</span>)}</span>
          </div>
          <p>{p.mechanism}{p.provisional && "（按题名暂定）"}</p>
          <small lang="en">{p.title}</small>
        </button>
        <div className="row-tools">
          {p.mapped && <button type="button" className="icon-button" title="在图中定位"
            aria-label={`在图中定位 ${p.shortTitle}`} onClick={() => locate(p.id)}><Icon name="focus" /></button>}
          <SaveButton paper={p} store={store} />
        </div>
      </article></Fragment>)}
    </div>
    <footer className="collection-footer">
      <span>{saved && (store.temporary ? "当前浏览器仅能临时保存 · " : "收藏保存在此浏览器 · ")}{skip > 0 ? `${skip} 篇书目待补，未计入导出` : `文献更新于 ${atlas.updatedAt}`}</span>
      <a href={`${REPO}#conference-papers`} target="_blank" rel="noreferrer">按会议与期刊浏览 ↗</a>
    </footer>
  </section>;
}
