import { lazy, Suspense, ViewTransition, useEffect, useMemo, useState } from "react";
import { DOCKED, useMedia } from "./useMedia";
import { atlas, mapPapers, paperById, REPO, searchIndex, stationById } from "./atlas";
import type { PaperIndex } from "./atlas";
import { home, routeSearch } from "./location";
import type { View } from "./location";
import { searchPapers } from "./search";
import { useReader, useSaved } from "./useReader";
import type { Reader, Saved } from "./useReader";
import { Icon } from "./components/Icons";
import type { IconName } from "./components/Icons";
import { Popover } from "./components/controls";
import { FilterButton, FilterTags } from "./components/Filters";
import Directions from "./components/Directions";
import QuickFind from "./components/QuickFind";
import GuideStrip, { MatchStrip } from "./components/GuideStrip";
import { useEvolution } from "./components/Evolution";
import ResearchMap from "./components/ResearchMap";
import Library from "./components/Library";
import LoadBoundary from "./components/LoadBoundary";

const MapExport = lazy(() => import("./components/MapExport"));
const Datasets = lazy(() => import("./components/Datasets"));
const PaperReader = lazy(() => import("./components/PaperReader"));

function Header({ reader, store }: { reader: Reader; store: Saved }) {
  const item = (view: View, icon: IconName, label: string, count?: number) =>
    <a className={`nav-${view}`} aria-current={reader.state.view === view ? "page" : undefined}
      href={`./${routeSearch({ ...home, view })}`}
      onClick={e => {
        if (e.metaKey || e.ctrlKey || e.shiftKey || e.altKey) return;
        e.preventDefault();
        reader.navigate({ ...home, view });
      }}><Icon name={icon} /><span>{label}</span>{!!count && <small>{count}</small>}</a>;
  return <header className="header">
    <a className="brand" href="./" onClick={e => {
      if (!e.metaKey && !e.ctrlKey && !e.shiftKey) { e.preventDefault(); reader.navigate(home); }
    }}><img src="./favicon.svg" width={34} height={34} alt="" />Thinking with VAD</a>
    <nav aria-label="主要导航">
      {item("map", "map", "研究地图")}
      {item("papers", "papers", "论文库", atlas.papers.length)}
      {item("datasets", "data", "数据集", atlas.datasets.length)}
      {item("saved", "saved", "收藏", store.saved.size)}
    </nav>
    <a className="github" target="_blank" rel="noreferrer" href={REPO} aria-label="GitHub 仓库">
      <svg viewBox="0 0 24 24" width="19" height="19" fill="currentColor" aria-hidden="true">
        <path d="M12 .6a11.7 11.7 0 0 0-3.7 22.8c.6.1.8-.25.8-.57v-2.26c-3.25.7-3.94-1.39-3.94-1.39-.53-1.36-1.3-1.72-1.3-1.72-1.07-.72.08-.71.08-.71 1.18.08 1.8 1.21 1.8 1.21 1.05 1.8 2.75 1.28 3.43.98.1-.76.41-1.28.75-1.57-2.6-.3-5.33-1.3-5.33-5.79 0-1.28.46-2.32 1.2-3.15-.12-.3-.52-1.49.12-3.1 0 0 .98-.32 3.22 1.2a11.2 11.2 0 0 1 5.85 0c2.24-1.52 3.22-1.2 3.22-1.2.64 1.61.24 2.8.12 3.1a4.56 4.56 0 0 1 1.2 3.15c0 4.5-2.74 5.49-5.35 5.78.42.36.8 1.08.8 2.18v3.3c0 .32.2.68.8.56A11.7 11.7 0 0 0 12 .6Z" />
      </svg>GitHub <Icon name="external" size={14} />
    </a>
  </header>;
}

function MapPage({ reader, results, docked }: { reader: Reader; results: PaperIndex[]; docked: boolean }) {
  const { state, update, navigate, openPaper } = reader;
  const [expanded, setExpanded] = useState(false);
  const compact = useMedia("(max-width: 1023px)");
  const guide = atlas.guides.find(g => g.id === state.guide);
  const stations = useMemo(() => guide
    ? guide.steps.map(s => paperById.get(s.paperId)!).filter(p => p.mapped)
    : results.filter(p => p.mapped), [guide, results]);

  const matches = useMemo(() => compact && !guide && stations.length && stations.length < mapPapers.length
    ? [...stations].sort((a, b) => stationById.get(a.id)!.x - stationById.get(b.id)!.x) : null, [compact, guide, stations]);
  const focus = matches && !matches.some(p => p.id === state.focus) ? matches[0].id : state.focus;
  const timeline = useEvolution(stations.length === mapPapers.length && !state.focus && !guide, !!state.paper);
  const band = timeline.band;
  const reading = docked && stations.some(p => p.id === state.paper) ? state.paper : "";
  const select = (id: string) => openPaper(id, state.cluster, !!matches);
  // A search result may sit outside the current route, filter or guide.
  const find = (id: string) => {
    const paper = paperById.get(id)!;
    if (paper.mapped && !stations.includes(paper)) navigate({ ...home, paper: id });
    else openPaper(id, paper.methods.includes(state.cluster) ? state.cluster : "");
  };
  const count = band ? stations.filter(p => p.mapYear <= band.year).length : stations.length;
  useEffect(() => {
    if (!expanded || state.paper) return;
    function onKey(e: KeyboardEvent) { if (e.key === "Escape") setExpanded(false); }
    document.addEventListener("keydown", onKey);
    return () => document.removeEventListener("keydown", onKey);
  }, [expanded, state.paper]);
  const browse = () => navigate({ ...state, view: "papers", guide: "", focus: "" });
  const reset = () => navigate(home, false);
  return <section className={`map-page${expanded ? " expanded" : ""}${guide ? " guiding" : ""}`}>
    <div className="map-heading">
      <h1>视觉异常理解研究线路图</h1>
      <span className="map-count" aria-live="polite">{count} 个站点</span>
      <span className="map-hint">一站一篇论文，颜色表示研究方向，从左到右按年份排列</span>
      <div className="current-tags"><FilterTags reader={reader} /></div>
      <div className="tools">
        <QuickFind onSelect={find} onBrowse={q => navigate({ ...home, view: "papers", q })} />
        {!guide && <FilterButton reader={reader} source={mapPapers} count={stations.length} />}
        {!band && <Popover label="导出" name="export" disabled={!stations.length}>{close =>
          <LoadBoundary dismiss={close}><Suspense fallback={<span>准备中…</span>}>
            <MapExport papers={stations} cluster={state.cluster} onDone={close} />
          </Suspense></LoadBoundary>}
        </Popover>}
        <button className="icon-button" onClick={() => setExpanded(!expanded)}
          title={expanded ? "退出大图" : "展开地图"} aria-label={expanded ? "退出大图" : "展开地图"}>
          <Icon name={expanded ? "shrink" : "expand"} />
        </button>
      </div>
    </div>
    <div className="map-frame">
      <Directions value={state.cluster} all={!state.cluster && !guide} onSelect={cluster => update({ guide: "", cluster })}
        onAll={() => { timeline.stop(); navigate({ ...home, paper: docked ? state.paper : "" }, false); }} />
      <ResearchMap timeline={timeline} papers={stations} onSelect={select} reading={reading}
        guide={!!guide} cluster={state.cluster} focus={focus}
        onBrowse={browse} otherCount={results.length - stations.length} onReset={reset} />
    </div>
    {!expanded && <div className="guide-dock">{matches
      ? <MatchStrip reader={reader} matches={matches} focus={focus} total={results.length} browse={browse} />
      : <GuideStrip reader={reader} guide={guide} />}</div>}
  </section>;
}

export default function App() {
  const reader = useReader();
  const store = useSaved();
  const docked = useMedia(DOCKED);
  const { state } = reader;
  const { q, venue, year, cluster, task, dataset, code, sort, view } = state;
  const savedOnly = view === "saved" ? store.saved : null;
  const source = useMemo(() => savedOnly ? atlas.papers.filter(p => savedOnly.has(p.id)) : atlas.papers, [savedOnly]);
  const results = useMemo(() => {
    if (view === "datasets" || (view === "map" && !(q || venue || year || cluster || task || dataset || code))) return source;
    return searchPapers(source, { q, venue, year, cluster, task, dataset, code }, searchIndex(q), sort);
  }, [source, q, venue, year, cluster, task, dataset, code, sort, view]);
  const selected = paperById.get(state.paper);
  useEffect(() => {
    const title = selected?.shortTitle ?? { map: "视觉异常理解研究线路图", papers: "论文库", saved: "收藏", datasets: state.metric ? "评估指标" : "数据集" }[view];
    document.title = `${title} · Thinking with VAD`;
  }, [view, selected, state.metric]);

  // "/" reaches the search field of the current page.
  useEffect(() => {
    function onKey(e: KeyboardEvent) {
      if (e.key !== "/" || e.metaKey || e.ctrlKey || e.altKey || e.isComposing) return;
      if (e.target instanceof Element && e.target.closest("input, textarea, select, [contenteditable]")) return;
      const field = document.querySelector<HTMLInputElement>('main input[type="search"]');
      if (!field || document.querySelector("dialog:modal")) return;
      e.preventDefault();
      field.focus();
      field.select();
    }
    document.addEventListener("keydown", onKey);
    return () => document.removeEventListener("keydown", onKey);
  }, []);

  return <div className={`app view-${view}${docked && selected ? " reading" : ""}`}>
    <a className="skip-link" href="#main">跳到主要内容</a>
    <Header reader={reader} store={store} />
    <ViewTransition name="reading-view">
    <main id="main" tabIndex={-1} key={view}>
      {view === "map" ? <MapPage reader={reader} results={results} docked={docked} /> :
        view === "datasets" ? <LoadBoundary><Suspense fallback={<p className="loading">正在打开数据集…</p>}>
          <Datasets reader={reader} />
        </Suspense></LoadBoundary> :
        <Library reader={reader} source={source} results={results} store={store} />}
    </main>
    </ViewTransition>
    {selected && <LoadBoundary dismiss={reader.closePaper}>
      <Suspense fallback={<div role="status" className="loading">正在打开论文…</div>}>
        <PaperReader reader={reader} paper={selected} store={store} docked={docked} />
      </Suspense>
    </LoadBoundary>}
  </div>;
}
