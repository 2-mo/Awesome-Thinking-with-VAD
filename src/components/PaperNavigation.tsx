import { atlas, clusterById, paperById } from "../atlas";
import type { PaperIndex } from "../atlas";
import type { Reader } from "../useReader";
import { adjacentPapers } from "./paper-navigation";
import { guideTitle } from "./GuideStrip";
import { Icon } from "./Icons";

export default function PaperNavigation({ paper, reader }: { paper: PaperIndex; reader: Reader }) {
  const { state, openPaper, navigate } = reader;
  const guide = atlas.guides.find(g => g.id === state.guide && g.steps.some(s => s.paperId === paper.id));
  const lines = atlas.lines.filter(l => l.paperRoutes.some(route => route.includes(paper.id)));
  const line = lines.find(l => l.id === state.line)
    ?? lines.find(l => l.id === state.cluster) ?? lines.find(l => l.id === paper.cluster) ?? lines[0];
  if (!line && !guide) return null;
  const adjacent = adjacentPapers(guide ? { paperRoutes: [guide.steps.map(s => s.paperId)] } : line, paper.id);

  return <nav className="paper-navigation" aria-label={guide ? "按问题阅读" : "沿线路阅读"}>
    <div className="reading-heading">
      <span>{guide ? "按问题阅读" : "沿线路阅读"}</span>
      {guide ? <strong>{guideTitle(guide)}</strong> : lines.length > 1
        ? <select aria-label="切换阅读方向" value={line.id} onChange={e => navigate({ ...state, line: e.target.value }, false)}>
          {lines.map(l => <option key={l.id} value={l.id}>{clusterById.get(l.id)?.name}</option>)}
        </select>
        : <strong>{clusterById.get(line.id)?.name}</strong>}
    </div>
    <div className="reading-steps">
      {(["previous", "next"] as const).map(dir => {
        const prev = dir === "previous";
        if (!adjacent[dir].length) return null;
        return <div key={dir}>
          <span>{prev ? "上一篇" : "下一篇"}</span>
          {adjacent[dir].map(id => {
            const choice = paperById.get(id)!;
            return <button type="button" key={id} onClick={() => openPaper(id, guide ? "" : line.id)}
              title={choice.title} aria-label={`${prev ? "上一篇" : "下一篇"} ${choice.shortTitle}，${choice.mechanism}`}>
              <strong>{prev && <Icon name="left" size={14} />}{choice.shortTitle}{!prev && <Icon name="arrow" size={14} />}</strong>
              <span>{choice.mechanism}</span>
            </button>;
          })}
        </div>;
      })}
    </div>
  </nav>;
}
