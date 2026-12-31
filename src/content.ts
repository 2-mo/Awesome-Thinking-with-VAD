import datasets from "virtual:vad-datasets";
import metrics from "virtual:vad-metrics";

export { datasets, metrics };
export type DatasetCard = typeof datasets[number];
export const metricById = new Map(metrics.map(m => [m.id, m]));
export const availability = { available: "已开放", partial: "部分开放", gated: "需授权", pending: "待发布", unverified: "待核验" };
export const datasetKinds = { original: "原始数据", annotation: "派生标注", resplit: "重新划分", mixed: "混合来源" };
export const updatedAt = datasets.flatMap(d => [d.availability?.verifiedAt, d.evaluation?.verifiedAt])
  .filter((d): d is string => !!d).sort().at(-1);
