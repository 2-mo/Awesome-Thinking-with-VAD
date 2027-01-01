import { atlas, paperById, clusterById } from "../atlas";
import type { PaperIndex } from "../atlas";
import { home } from "../location";
import type { Reader } from "../useReader";
import type { Guide } from "../types";
import { Icon } from "./Icons";

const prompts: Record<string, string> = {
  "from-detection": "什么算异常？",
  "long-active": "长视频该看哪里？",
  "understand-anomaly": "解释有证据吗？",
  "evaluate-understanding": "评测可信吗？",
};
export const guideTitle = (guide: Guide) => prompts[guide.id] ?? guide.title;

// The narrow map cannot show every filtered match at reading size. Step in
// screen order without implying that two results are connected by a route.
export function MatchStrip({ reader, matches, focus, total, browse }: {
  reader: Reader; matches: PaperIndex[]; focus: string; total: number; browse: () => void;
}) {
  const index = matches.findIndex(p => p.id === focus);
  const current = matches[index];
  const jump = (i: number) => reader.update({ focus: matches[i].id });
  return <section className="guide-strip matches" aria-label="筛选结果">
    <div className="guide-intro">
      <span>第 {index + 1} / {matches.length} 站</span>
      <button type="button" className="text-action" onClick={browse}>论文库 {total} 篇 <Icon name="arrow" size={14} /></button>
      <button type="button" className="icon-button" onClick={() => reader.navigate(home, false)} aria-label="清除筛选"><Icon name="close" /></button>
    </div>
    <div className="guide-now" aria-live="polite">
      {matches.length > 1 && <button type="button" className="icon-button" disabled={!index}
        onClick={() => jump(index - 1)} aria-label="上一个结果"><Icon name="left" /></button>}
      <button type="button" className="guide-current" onClick={() => reader.openPaper(focus, reader.state.cluster)}>
        <strong>{current.shortTitle} <Icon name="external" size={14} /></strong>
        <span>{current.mechanism}</span>
      </button>
      {matches.length > 1 && <button type="button" className="icon-button" disabled={index === matches.length - 1}
        onClick={() => jump(index + 1)} aria-label="下一个结果"><Icon name="arrow" /></button>}
    </div>
  </section>;
}

// Each dot is one paper of the guide in the color of its route.
function MiniRoute({ guide }: { guide: Guide }) {
  const colors = guide.steps.map(s => clusterById.get(paperById.get(s.paperId)!.cluster)!.color);
  const width = (colors.length - 1) * 17 + 12;
  return <span className="mini-route"><svg width={width} height="12" viewBox={`0 0 ${width} 12`} aria-hidden="true">
    {colors.slice(1).map((color, i) => <path key={i} d={`M${6 + i * 17} 6h17`} stroke={color} strokeWidth="2.4" />)}
    {colors.map((color, i) => <circle key={i} cx={6 + i * 17} cy="6" r="3.8" fill="white" stroke={color} strokeWidth="2.2" />)}
  </svg><small>{colors.length} 篇</small></span>;
}

export default function GuideStrip({ reader, guide }: { reader: Reader; guide?: Guide }) {
  const { navigate, state, openPaper } = reader;
  if (!guide) return <nav aria-label="按问题阅读" className="questions">
    {atlas.guides.map(g => <button type="button" key={g.id} onClick={() =>
      navigate({ ...home, guide: g.id, focus: g.steps[0].paperId })}>
      <span className="question-text"><strong>{guideTitle(g)}</strong><small>{g.title}</small></span>
      <MiniRoute guide={g} />
    </button>)}
  </nav>;

  const index = Math.max(0, guide.steps.findIndex(s => s.paperId === state.focus));
  const paper = paperById.get(guide.steps[index].paperId)!;
  const jump = (i: number) => state.paper ? openPaper(guide.steps[i].paperId)
    : navigate({ ...state, focus: guide.steps[i].paperId }, false);
  return <section className="guide-strip" aria-label={guideTitle(guide)}>
    <div className="guide-intro">
      <strong>{guideTitle(guide)}</strong>
      <span>{index + 1} / {guide.steps.length}</span>
      <button type="button" className="icon-button" onClick={() => navigate(home)} aria-label="退出导读"><Icon name="close" /></button>
    </div>
    <div className="guide-now" aria-live="polite">
      <button type="button" className="icon-button" disabled={!index} onClick={() => jump(index - 1)} aria-label="导读上一篇"><Icon name="left" /></button>
      <div className="guide-stops">
        {guide.steps.map(({ paperId }, i) => {
          const p = paperById.get(paperId)!;
          return <button key={paperId} type="button" aria-current={i === index ? "step" : undefined}
            onClick={() => openPaper(paperId)} title={p.title}>
            <strong><i style={{ borderColor: clusterById.get(p.cluster)!.color }} />{p.shortTitle}</strong>
            <span>{p.mechanism}</span>
          </button>;
        })}
      </div>
      <button type="button" className="guide-current" onClick={() => openPaper(paper.id)}>
        <strong>{paper.shortTitle} <Icon name="external" size={14} /></strong>
        <span>{paper.mechanism}</span>
      </button>
      {index < guide.steps.length - 1
        ? <button type="button" className="icon-button" onClick={() => jump(index + 1)} aria-label="导读下一篇"><Icon name="arrow" /></button>
        : <button type="button" className="icon-button" onClick={() => navigate(home)} aria-label="完成导读"><Icon name="check" /></button>}
    </div>
  </section>;
}
