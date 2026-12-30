/**
 * Optional maintenance step after adding or replacing original paper figures.
 * Uses the cwebp CLI (libwebp). Commit the small previews with their sources.
 * The regular build and CI only read them and do not need a native encoder.
 */
import { readFile, mkdir, rm, writeFile } from "node:fs/promises";
import { execFileSync } from "node:child_process";
import { fileURLToPath } from "node:url";
import { readCatalog } from "./catalog.mjs";

const path = name => fileURLToPath(new URL(`../${name}`, import.meta.url));
const only = process.argv.slice(2);
const catalog = await readCatalog();
const papers = catalog.papers.filter(p => p.figure && (!only.length || only.includes(p.id)));
await mkdir(path("assets/previews/reader"), { recursive: true });
for (const { id, figure } of papers) {
  const source = path(figure.src);
  const bytes = await readFile(source);
  // Never crop. Scale the longer side of very tall PNGs, keeping aspect ratio.
  const png = bytes.toString("ascii", 1, 4) === "PNG";
  const width = png ? bytes.readUInt32BE(16) : Infinity;
  const height = png ? bytes.readUInt32BE(20) : Infinity;
  const dimensions = height > 1.25 * width ? ["0", "650"] : ["520", "0"];
  execFileSync("cwebp", ["-quiet", "-q", "78", "-m", "5", "-resize", ...dimensions,
    source, "-o", path(`assets/previews/${id}.webp`)]);

  // Preserve text in figures at ~2x the reader width. Only keep a second size
  // when it makes a material difference. Full-resolution downloads stay intact.
  const reader = path(`assets/previews/reader/${id}.webp`);
  if (bytes.length > 160_000) {
    const resize = width <= 1280 && height <= 960 ? [] :
      height > width * .75 ? ["-resize", "0", "960"] : ["-resize", "1280", "0"];
    const webp = execFileSync("cwebp", ["-quiet", "-q", "88", "-sharp_yuv", "-m", "5", ...resize,
      source, "-o", "-"], { maxBuffer: 8 * 1024 * 1024 });
    if (webp.length < bytes.length * .75) {
      await writeFile(reader, webp);
      continue;
    }
  }
  await rm(reader, { force: true });
}
console.log(`Generated ${papers.length} paper previews.`);
