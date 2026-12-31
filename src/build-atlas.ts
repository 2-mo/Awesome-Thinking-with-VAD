import type { Catalog, Paper } from "./types.ts";
import { isMapPaper, paperMethods, paperContribution, publicationKind, timelineYear } from "./publication.ts";
import { createPublicationLayout } from "./components/publication-layout.ts";
import { MAP_CANVAS_WIDTH } from "./components/map-typography.ts";
import { createMapRouteLabels } from "./components/map-route-labels.ts";
import { createMapLegend } from "./components/map-legend.ts";
import { createResearchBackdrop } from "./components/research-regions.ts";
import { screenLabels } from "./components/screen-labels.ts";
import { metroPath } from "./components/metro-path.ts";

export function indexPaper(paper: Paper) {
  const { id, shortTitle, title, summary, mechanism, cluster, tasks, tags, venue, year, datasetIds, citation } = paper;
  return {
    id, shortTitle, title, summary, mechanism, cluster, tasks, tags, venue, year, datasetIds,
    mapped: isMapPaper(paper), methods: paperMethods(paper), kind: paperContribution(paper),
    publication: publicationKind(paper), mapYear: timelineYear(paper), scene: paper.mapIcon?.kind,
    illustrated: !!paper.figure, code: !!paper.links.code, status: citation.version, provisional: !!paper.classification,
    arxiv: (citation.version !== "pending" && citation.arxivId) || paper.links.paper.match(/arxiv\.org\/(?:abs|pdf)\/(\d{4}\.\d+)/)?.[1],
    ...citation.version === "pending" ? {} : {
      authors: citation.authors, doi: citation.doi, bibKey: citation.key,
    },
  };
}
export type PaperIndex = ReturnType<typeof indexPaper>;

// All geometry depends on the complete editorial selection, never on the current query.
// Compute the expensive routing and collision checks once in Vite, including in dev.
export function buildAtlas(catalog: Catalog) {
  const network = createPublicationLayout(catalog.papers.filter(isMapPaper), catalog.clusters, { width: MAP_CANVAS_WIDTH });
  const { stations, years, plotBounds, width } = network;
  const routeLabels = createMapRouteLabels(network);
  const legend = createMapLegend(network, routeLabels);
  const { mountains } = createResearchBackdrop(network, [legend, ...routeLabels]);
  const height = Math.max(plotBounds.y + plotBounds.height + 28, legend.y + legend.height + 24);
  const stops = [...stations.values()];
  const lines = network.lines.map(({ id, label, color, branchOf, tracks, paperRoutes }) => {
    const points = [...network.junctions, ...stops.flatMap(s => s.platforms.filter(p => p.lineId === id))];
    const boxes = stops.map(s => s.label);
    return { id, label, color, branchOf, paperRoutes, tracks,
      path: tracks.map(track => metroPath(track, points, boxes)).join(" ") };
  });
  const papers = catalog.papers.map(indexPaper);
  const mapped = new Map(papers.filter(p => p.mapped).map(p => [p.id, p]));
  // Store offsets from each stop, in pixels at that level, in station order.
  // Avoid font measurement and label packing in the pointer/animation path.
  const levels = [.04, .068, .095, .125, .14, .15, .168, .186, .205, .23, .26].map(scale => {
    const boxes = screenLabels({ stations: stops, width, lines }, mapped, scale);
    const font = boxes.values().next().value?.fontSize ?? 11;
    return { scale, font, positions: stops.map(s => {
      const b = boxes.get(s.paperId);
      return b ? [Math.round(b.x - s.x * scale), Math.round(b.y - s.y * scale), b.fit ? -b.width : b.width] : null;
    }) };
  });
  return {
    width, height, years, plotBounds, routeLabels, legend, mountains, lines, stations: stops, levels,
    updatedAt: catalog.updatedAt, papers,
    metricIds: catalog.metrics.map(m => m.id),
    clusters: catalog.clusters.map(({ id, name, nameEn, color, question, branchOf }) =>
      ({ id, name, nameEn, color, question, branchOf })),
    datasets: catalog.datasets.map(({ id, name }) => ({ id, name })),
    guides: catalog.guides,
  };
}
export type Atlas = ReturnType<typeof buildAtlas>;


// Reader cards need the verified links, not the full editorial archive or artwork.
export function buildDatasets(catalog: Catalog) {
  return catalog.datasets.map(({ sources, thumbnail, ...item }) => item);
}

export function buildNotes(catalog: Catalog) {
  const papers = catalog.papers.map(p => {
    const { id, verifiedAt, comparison, datasetIds, links, takeaway, limitation, figure } = p;
    const { version, year } = p.citation;
    const note = p.citation.version === "pending" ? p.citation.note : undefined;
    const sources = [
      ...p.sources, ...(p.secondaryMethods || []).map(m => m.evidence),
      ...catalog.clusters.filter(c => c.branchAt?.paperId === id).map(c => c.branchAt!.evidence),
      ...(p.contribution ? [p.contribution.evidence] : []),
      ...(p.classification ? [p.classification.evidence] : []),
      ...p.citation.sources,
    ].filter((source, i, all) => all.findIndex(s => s.url === source.url && s.note === source.note) === i);
    return { id, verifiedAt, comparison, datasetIds, links, takeaway, limitation, figure,
      citation: { version, year, note }, sources };
  });
  return { papers, extensions: catalog.relations.filter(r => r.type === "extends") };
}
