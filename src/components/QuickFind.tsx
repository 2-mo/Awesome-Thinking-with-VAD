import { useId, useMemo, useState } from "react";
import { atlas, searchIndex } from "../atlas";
import { publicationVenue } from "../publication";
import { clearFilters, searchPapers } from "../search";
import { StationMark } from "./Directions";
import { Icon } from "./Icons";

const LIMIT = 7;

// Jump to one paper from the map. The library remains the place for browsing results.
export default function QuickFind({ onSelect, onBrowse }: { onSelect: (id: string) => void; onBrowse: (q: string) => void }) {
  const [q, setQ] = useState("");
  const [open, setOpen] = useState(false);
  const [active, setActive] = useState(0);
  const id = useId();
  const found = useMemo(() => q.trim()
    ? searchPapers(atlas.papers, { ...clearFilters, q }, searchIndex(q)) : [], [q]);
  const shown = found.slice(0, LIMIT);
  const more = found.length > LIMIT;
  const expanded = open && !!q.trim();
  const count = shown.length + (more ? 1 : 0);
  const choose = (i: number) => {
    const paper = shown[i];
    if (!paper && !more) return;
    setOpen(false);
    (document.activeElement as HTMLElement | null)?.blur();
    if (paper) { setQ(""); onSelect(paper.id); } else onBrowse(q);
  };
  return <div className="finder" role="search" onBlur={e => {
    if (!e.currentTarget.contains(e.relatedTarget)) setOpen(false);
  }}>
    <label><Icon name="search" size={17} />
      <input type="search" value={q} placeholder="搜索论文、作者、数据集" aria-label="搜索论文" autoComplete="off"
        role="combobox" aria-autocomplete="list" aria-expanded={expanded} aria-controls={`${id}-list`}
        aria-activedescendant={expanded && count ? `${id}-${active}` : undefined}
        onFocus={() => setOpen(true)}
        onChange={e => { setQ(e.target.value); setActive(0); setOpen(true); }}
        onKeyDown={e => {
          if (e.nativeEvent.isComposing) return;
          if (e.key === "ArrowDown" || e.key === "ArrowUp") {
            e.preventDefault();
            if (count) setActive((active + (e.key === "ArrowDown" ? 1 : count - 1)) % count);
          } else if (e.key === "Enter") choose(active);
          else if (e.key === "Escape") {
            e.preventDefault();
            e.stopPropagation();
            if (q) setQ(""); else e.currentTarget.blur();
          }
        }} />
      <kbd aria-hidden="true">/</kbd></label>
    {expanded && <div className="finder-results">
      <ul id={`${id}-list`} role="listbox" aria-label="匹配的论文">
        {shown.map((p, i) => <li key={p.id} id={`${id}-${i}`} role="option" aria-selected={i === active}
          onPointerMove={() => setActive(i)} onPointerDown={e => e.preventDefault()} onClick={() => choose(i)}>
          <StationMark paper={p} /><strong>{p.shortTitle}</strong>
          <span>{p.mechanism}</span><small>{publicationVenue(p.venue)} {p.year}</small>
        </li>)}
        {more && <li id={`${id}-${LIMIT}`} role="option" aria-selected={active === LIMIT} className="finder-more"
          onPointerMove={() => setActive(LIMIT)} onPointerDown={e => e.preventDefault()} onClick={() => choose(LIMIT)}>
          在论文库查看全部 {found.length} 篇<Icon name="arrow" size={15} /></li>}
      </ul>
      {!found.length && <p role="status">没有匹配的论文</p>}
    </div>}
  </div>;
}
