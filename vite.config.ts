import { defineConfig } from "vite";
import react from "@vitejs/plugin-react";
import raw from "./data/catalog.json" with { type: "json" };
import { buildAtlas, buildDatasets, buildNotes } from "./src/build-atlas.ts";
import type { Catalog } from "./src/types.ts";

const catalog = raw as Catalog;
const modules = new Map<string, () => unknown>([
  ["virtual:vad-atlas", () => buildAtlas(catalog)],
  ["virtual:vad-notes", () => buildNotes(catalog)],
  ["virtual:vad-datasets", () => buildDatasets(catalog)],
  ["virtual:vad-metrics", () => catalog.metrics],
]);

export default defineConfig({
  plugins: [react(), {
    name: "vad-atlas",
    resolveId: id => modules.has(id) ? "\0" + id : null,
    load(id) {
      const build = modules.get(id.slice(1));
      if (build) return `export default JSON.parse(${JSON.stringify(JSON.stringify(build()))})`;
    },
  }],
  base: "./",
  build: { outDir: "docs", emptyOutDir: true, sourcemap: false },
});
