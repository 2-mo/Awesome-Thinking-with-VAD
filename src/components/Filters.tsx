import { atlas, clusterById, searchIndex } from "../atlas";
import type { PaperIndex } from "../atlas";
import type { Reader } from "../useReader";
import { publicationVenue } from "../publication";
import { clearFilters, keywords, matches } from "../search";
import type { Filters } from "../search";
import { Popover } from "./controls";
import { Icon } from "./Icons";

type Props = { reader: Reader; source: PaperIndex[]; count: number };
type Field = Exclude<keyof Filters, "q" | "code">;
const fields: Record<Field, string> = {
  cluster: "研究方向", venue: "会议或期刊", year: "发表年份", task: "任务", dataset: "关联数据集",
};
const optionsOf = (p: PaperIndex, field: Field) => {
  switch (field) {
    case "cluster": return p.methods;
    case "task": return p.tasks;
    case "venue": return [publicationVenue(p.venue)];
    case "year": return [String(p.year)];
    case "dataset": return p.datasetIds;
  }
};
const displayName = (field: keyof Filters, value: string | boolean) => {
  if (field === "cluster") return clusterById.get(String(value))?.name;
  if (field === "dataset") return atlas.datasets.find(d => d.id === value)?.name;
  if (field === "code") return "有代码";
  return String(value);
};

export function activeFilters(reader: Reader) {
  return (Object.keys(clearFilters) as (keyof Filters)[]).filter(key =>
    reader.state[key] && !(key === "cluster" && reader.state.view === "map") && !(key === "q" && reader.state.view !== "map"));
}

export function FilterTags({ reader }: { reader: Reader }) {
  return activeFilters(reader).map(key => <button key={key} className="filter-tag" onClick={() =>
    reader.update({ [key]: clearFilters[key] })}>{displayName(key, reader.state[key])}<Icon size={14} name="close" /></button>);
}

function Options({ reader, source, count, close }: Props & { close: () => void }) {
  const { state, update } = reader;
  const words = keywords(state.q);
  const map = state.view === "map";
  const available = (field: keyof Filters) => source.filter(p =>
    matches(p, { ...state, [field]: clearFilters[field] }, words, searchIndex(state.q)));
  const codes = available("code").filter(p => p.code).length;
  return <>
    <div className="pop-heading">筛选论文<button type="button" className="icon-button" aria-label="关闭筛选" onClick={close}>
      <Icon name="close" /></button></div>
    {(Object.keys(fields) as Field[]).filter(key => !map || key !== "cluster").map(key => {
      const values = available(key).flatMap(p => optionsOf(p, key));
      const options = [...new Set(state[key] ? [state[key], ...values] : values)];
      options.sort((a, b) => key === "year" ? +b - +a :
        (displayName(key, a) ?? a).localeCompare(displayName(key, b) ?? b, "zh-CN"));
      return <label key={key}>
        <span>{fields[key]}</span>
        <select value={state[key]} onChange={e => update({ [key]: e.target.value })}>
          <option value="">全部</option>
          {options.map(v => <option key={v} value={v}>{displayName(key, v)}（{values.filter(x => x === v).length}）</option>)}
        </select>
      </label>;
    })}
    <label className="check"><input type="checkbox" checked={state.code} onChange={e => update({ code: e.target.checked })}
      disabled={!codes && !state.code} />有代码链接（{codes}）</label>
    <div className="pop-actions">
      <button className="text-action" onClick={() => update({ ...clearFilters, q: map ? "" : state.q })}>重置</button>
      <button className="primary" onClick={close}>查看 {count} 篇</button>
    </div>
  </>;
}
export function FilterButton(props: Props) {
  return <Popover name="filter" label="筛选" count={activeFilters(props.reader).length}>
    {close => <Options {...props} close={close} />}
  </Popover>;
}
