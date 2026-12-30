const paths = {
  play: "M6 4.5 19 12 6 19.5Z",
  pause: "M6 5h3v14H6zm9 0h3v14h-3z",
  map: "m3 5 6-2 6 2 6-2v16l-6 2-6-2-6 2Zm6-2v16m6-14v16",
  papers: "M4 4h4v16H4zm4 0h4v16H8zM13 5l4-1 4 15-4 1z",
  data: "M3.5 6a8.5 3 0 1 0 17 0 8.5 3 0 1 0-17 0v12a8.5 3 0 0 0 17 0V6M3.5 12a8.5 3 0 0 0 17 0",
  saved: "M5 4.5A1.5 1.5 0 0 1 6.5 3h11A1.5 1.5 0 0 1 19 4.5V21l-7-4.5L5 21Z",
  link: "m10 14 4-4m-5-2 3-3a5 5 0 1 1 7 7l-3 3M8 9l-3 3a5 5 0 1 0 7 7l3-3",
  copy: "M9 9h11v12H9zm6-4V3H4v12h1",
  file: "M5 3h9l5 5v13H5zm9 0v6h5M9 13h6m-6 4h4",
  arrow: "M4 12h16m-6-6 6 6-6 6",
  left: "M20 12H4m6 6-6-6 6-6",
  external: "M6 18 18 6M7 6h11v11",
  down: "m6 9 6 6 6-6",
  filter: "M3 7h4m4 0h10M3 17h10m4 0h4M7 5h4v4H7zm6 10h4v4h-4z",
  export: "M12 3v12m-5-5 5 5 5-5M4 15v5h16v-5",
  focus: "M5 12a7 7 0 1 1 14 0 7 7 0 1 1-14 0M12 2v5m0 10v5M2 12h5m10 0h5m-10 0h.01",
  fit: "M3.5 9V4H9m6 0h5.5v5M3.5 15v5H9m6 0h5.5v-5M8 9h8v6H8Z",
  expand: "M4 9V4h5m6 0h5v5M4 15v5h5m6 0h5v-5",
  shrink: "M9 4v5H4m16 0h-5V4M4 15h5v5m6 0v-5h5",
  plus: "M5 12h14M12 5v14",
  minus: "M5 12h14",
  close: "M6 6l12 12M6 18 18 6",
  search: "M18 10.5a7.5 7.5 0 1 1-15 0 7.5 7.5 0 1 1 15 0ZM16 16l5 5",
  check: "m4 12 5 5L20 6",
  reset: "M4 6v5h5M4 11a8 8 0 1 1 2 7",
  history: "M3 5v5h5M3 10a9 9 0 1 1 2 8M12 7v5l3 2",
  code: "m7 7-5 5 5 5m10-10 5 5-5 5M14 4l-4 16",
  list: "M9 6h12M9 12h12M9 18h12M3 6h1M3 12h1M3 18h1",
  info: "M21 12a9 9 0 1 1-18 0 9 9 0 1 1 18 0M12 11v6M12 7.5h.01",
  route: "M8 6h9a3 3 0 0 1 0 6H7a3 3 0 0 0 0 6h9M8 6a2.5 2.5 0 1 1-5 0 2.5 2.5 0 1 1 5 0Zm13 12a2.5 2.5 0 1 1-5 0 2.5 2.5 0 1 1 5 0Z",
  book: "M12 6Q8 3 2 5v14q6-2 10 1 4-3 10-1V5q-6-2-10 1Zm0 0v14",
};
export type IconName = keyof typeof paths;
export function Icon({ name, size = 18, fill = false }: { name: IconName; size?: number; fill?: boolean }) {
  return <svg aria-hidden="true" width={size} height={size} viewBox="0 0 24 24" stroke="currentColor"
    fill={fill ? "currentColor" : "none"} strokeWidth="1.8" strokeLinecap="round" strokeLinejoin="round">
    <path d={paths[name]} />
  </svg>;
}
