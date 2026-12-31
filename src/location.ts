import type { Atlas } from "./build-atlas";
import { publicationVenue } from "./publication.ts";
import { clearFilters } from "./search.ts";
import type { Filters, SortOrder } from "./search";

export const views = ["map", "papers", "datasets", "saved"] as const;
export type View = typeof views[number];
export type PageState = Filters & {
  view: View; paper: string; focus: string; sort: SortOrder; line: string; guide: string;
  resource: string; availability: string; metric: string;
};
export const home: PageState = {
  ...clearFilters, view: "map", paper: "", focus: "", sort: "recent", line: "", guide: "",
  resource: "", availability: "", metric: "",
};
export function readLocation(search: string, atlas: Pick<Atlas, "datasets" | "guides" | "clusters" | "papers" | "metricIds">): PageState {
  const params = new URLSearchParams(search);
  const get = (key: string) => params.get(key) || "";
  const view = views.find(v => v === get("view")) ?? "map";
  const { papers, datasets, clusters, guides } = atlas;
  const route = { ...home, view };
  const paper = papers.find(p => p.id === get("paper"));
  if (paper) {
    route.paper = paper.id;
    route.line = paper.methods.includes(get("line")) ? get("line") : "";
  }
  const guide = guides.find(g => g.id === get("guide"));
  if (view === "map" && guide) {
    route.guide = guide.id;
    route.focus = guide.steps.find(s => s.paperId === get("focus"))?.paperId ?? guide.steps[0].paperId;
    return route;
  }
  if (view === "datasets") {
    const metric = get("metric");
    if (metric === "all" || atlas.metricIds.includes(metric)) return { ...route, metric };
    if (["异常检测", "理解与推理", "异常检索"].includes(get("task"))) route.task = get("task");
    route.resource = datasets.find(d => d.id === get("resource"))?.id ?? "";
    if (["available", "partial", "gated", "pending", "unverified"].includes(get("availability"))) {
      route.availability = get("availability");
    }
    return route;
  }
  route.q = get("q");
  route.cluster = clusters.find(c => c.id === get("cluster"))?.id ?? "";
  const venue = publicationVenue(get("venue"));
  if (papers.some(p => publicationVenue(p.venue) === venue)) route.venue = venue;
  if (papers.some(p => String(p.year) === get("year"))) route.year = get("year");
  if (papers.some(p => p.tasks.includes(get("task")))) route.task = get("task");
  route.dataset = datasets.find(d => d.id === get("dataset"))?.id ?? "";
  route.code = get("code") === "1";
  if (view === "map") {
    route.focus = papers.find(p => p.id === get("focus") && p.mapped)?.id ?? "";
  } else if (get("sort") === "name" || get("sort") === "oldest") route.sort = get("sort") as SortOrder;
  return route;
}

// The guide follows the last paper read, including when the user closes it
// with the browser's Back button. Regular sessions keep their previous map.
export function resumeReading(route: PageState, id: string, atlas: Pick<Atlas, "guides" | "papers">) {
  const next = { ...route, paper: "", line: "" };
  if (route.view !== "map") return next;
  const guide = atlas.guides.find(g => g.id === route.guide);
  if (guide?.steps.some(s => s.paperId === id)) next.focus = id;
  else if (!guide && route.paper && !route.focus && !route.cluster &&
    !Object.keys(clearFilters).some(key => route[key as keyof Filters]) &&
    atlas.papers.some(p => p.id === id && p.mapped)) next.focus = id;
  return next;
}

export function routeSearch(route: PageState) {
  const params = new URLSearchParams();
  for (const key of Object.keys(home) as (keyof PageState)[]) {
    const value = route[key];
    if (value && value !== home[key]) params.set(key, value === true ? "1" : value);
  }
  return params.size ? `?${params}` : "";
}
