import type { Atlas, PaperIndex } from "./build-atlas";
import { publicationVenue } from "./publication.ts";

export type Filters = {
  q: string; cluster: string; venue: string; year: string; task: string; dataset: string; code: boolean;
};
export const clearFilters: Filters = { q: "", cluster: "", venue: "", year: "", task: "", dataset: "", code: false };

// Normalize paper aliases as well as author names. Keep the original names in the UI.
export function normalize(text: string) {
  return text.normalize("NFKD").toLowerCase().replace(/\p{M}/gu, "")
    .replace(/π/g, "pi").replace(/ψ/g, "psi").replace(/[\s\p{P}]+/gu, "");
}
export function keywords(query: string) {
  return query.trim().split(/\s+/).map(normalize).filter(Boolean);
}
export function buildSearchIndex(atlas: Pick<Atlas, "papers" | "clusters" | "datasets">) {
  const clusters = new Map(atlas.clusters.map(c => [c.id, [c.name, c.nameEn, c.id]]));
  const datasets = new Map(atlas.datasets.map(d => [d.id, d.name]));
  return new Map(atlas.papers.map(p => {
    const fields = [
      p.id, p.shortTitle, p.title, p.mechanism, p.summary, p.venue, p.year, p.doi, p.arxiv,
      ...p.tasks, ...p.tags ?? [], ...p.authors ?? [], ...p.methods.flatMap(id => clusters.get(id)),
      ...p.datasetIds.flatMap(id => [id, datasets.get(id)]),
    ];
    return [p.id, fields.filter(Boolean).map(f => normalize(String(f))).join(" ")];
  }));
}

export function matches(p: PaperIndex, filters: Filters, words: string[], index: Map<string, string>) {
  return (!filters.cluster || p.methods.includes(filters.cluster))
    && (!filters.venue || publicationVenue(p.venue) === filters.venue)
    && (!filters.year || String(p.year) === filters.year)
    && (!filters.task || p.tasks.includes(filters.task))
    && (!filters.dataset || p.datasetIds.includes(filters.dataset))
    && (!filters.code || p.code)
    && words.every(word => index.get(p.id)?.includes(word));
}

export type SortOrder = "recent" | "oldest" | "name";

const names = new Intl.Collator("en", { numeric: true });
export function searchPapers(papers: PaperIndex[], filters: Filters, index: Map<string, string>, sort: SortOrder = "recent") {
  const words = keywords(filters.q);
  const term = words.join("");
  const rank = (p: PaperIndex) => {
    const name = normalize(p.shortTitle);
    if (name === term || normalize(p.id) === term) return 0;
    if (name.startsWith(term)) return 1;
    if (name.includes(term)) return 2;
    return 3;
  };
  return papers.filter(p => matches(p, filters, words, index)).sort((a, b) =>
    (term && sort === "recent" ? rank(a) - rank(b) : 0)
    || (sort === "name" ? 0 : (a.year - b.year) * (sort === "oldest" ? 1 : -1))
    || names.compare(a.shortTitle, b.shortTitle));
}
