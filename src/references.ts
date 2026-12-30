// Read the actual generated bibliography. Any changes to the repository formatter
// therefore reach the clipboard and the downloaded files without a second formatter.
import bibliography from "../literature/references.bib?raw";
import type { PaperIndex } from "./build-atlas";

const entries = new Map(bibliography.trim().split(/\n\n(?=@)/).slice(1).map(entry =>
  [entry.slice(entry.indexOf("{") + 1, entry.indexOf(",")), entry]));
export function reference(paper: PaperIndex) {
  return paper.bibKey ? entries.get(paper.bibKey) : undefined;
}
export function downloadBib(papers: PaperIndex[]) {
  const selected = papers.map(reference).filter(Boolean);
  if (selected.length !== papers.filter(p => p.bibKey).length || !selected.length) {
    throw new Error("Incomplete bibliography");
  }
  const content = selected.length === entries.size ? bibliography : selected.join("\n\n") + "\n";
  const href = URL.createObjectURL(new Blob([content], { type: "application/x-bibtex;charset=utf-8" }));
  const link = document.createElement("a");
  link.href = href;
  link.download = `vad-${selected.length}.bib`;
  link.click();
  window.setTimeout(() => URL.revokeObjectURL(href), 1000);
}
