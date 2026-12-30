declare module "virtual:vad-atlas" {
  const data: import("./build-atlas").Atlas;
  export default data;
}
declare module "virtual:vad-notes" {
  const data: ReturnType<typeof import("./build-atlas").buildNotes>;
  export default data;
}
declare module "virtual:vad-datasets" {
  const data: import("./types").Dataset[];
  export default data;
}
