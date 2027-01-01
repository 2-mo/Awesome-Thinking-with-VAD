import { startTransition, useEffect, useEffectEvent, useRef, useState } from "react";
import { atlas, paperById } from "./atlas";
import { home, readLocation, resumeReading, routeSearch } from "./location";
import type { PageState } from "./location";

const read = () => readLocation(location.search, atlas);
const storageKey = "thinking-with-vad.saved.v1";

export function useReader() {
  const [state, setState] = useState(read);
  const pending = useRef<{ url: string; timer: number } | null>(null);
  const lastWrite = useRef(-Infinity);
  const cancel = () => {
    if (pending.current) window.clearTimeout(pending.current.timer);
    pending.current = null;
  };
  const onHistory = useEffectEvent(() => {
    cancel();
    let next = read();
    if (state.paper && state.guide && state.guide === next.guide && !next.paper) {
      next = resumeReading(next, state.paper, atlas);
      history.replaceState(history.state, "", location.pathname + routeSearch(next));
    }
    setState(next);
  });
  useEffect(() => {
    const handle = () => onHistory();
    window.addEventListener("popstate", handle);
    return () => { cancel(); window.removeEventListener("popstate", handle); };
  }, []);

  function navigate(next: PageState, push = true, parent?: PageState) {
    const url = location.pathname + routeSearch(next);
    const current = location.pathname + location.search;
    const previous = pending.current?.url ?? current;
    if (url === previous) return;
    cancel();
    if (push) {
      const scrollTop = document.querySelector(".scroll-list")?.scrollTop;
      const back = parent ? location.pathname + routeSearch(parent) : previous;
      // A dataset or metric can be opened from deep inside an expanded paper.
      const dialog = state.paper && document.querySelector<HTMLDialogElement>("dialog.paper-dialog[open]");
      const reading = dialog ? {
        id: state.paper, top: dialog.scrollTop, link: routeSearch(next),
        expanded: Array.from(dialog.querySelectorAll("details"), section => section.open),
      } : undefined;
      if (reading || scrollTop !== undefined || back !== current) {
        history.replaceState({ ...history.state, scrollTop, reading }, "", back);
      }
      const fromList = state.view === "datasets" && !state.metric;
      const origin = reading ? "paper" : fromList ? "datasets" : null;
      history.pushState({
        openedPaper: !!next.paper, scrollTop: next.paper ? scrollTop : 0,
        metricOrigin: next.metric ? origin : null,
      }, "", url);
    } else {
      // The docked reader leaves filters and routes in reach. After such a change,
      // closing the paper must keep it instead of going back to the earlier entry.
      const changed = (Object.keys(home) as (keyof PageState)[]).some(key =>
        !["paper", "line", "focus"].includes(key) && next[key] !== state[key]);
      const commit = () => {
        history.replaceState(!next.paper ? { scrollTop: 0 } : changed
          ? { ...history.state, openedPaper: false } : history.state, "", url);
        pending.current = null;
        lastWrite.current = performance.now();
      };
      // WebKit rate-limits the History API. Coalesce rapid typing and stepping
      // while painting each change immediately. A navigation flushes the URL.
      const rapid = next.q !== state.q || (!next.guide && next.focus && next.focus !== state.focus);
      if (rapid && performance.now() - lastWrite.current < 180) {
        pending.current = { url, timer: window.setTimeout(commit, 180) };
      } else commit();
    }
    if (next.view !== state.view && !window.matchMedia("(prefers-reduced-motion: reduce)").matches) {
      startTransition(() => setState(next));
    } else setState(next);
  }
  function update(patch: Partial<PageState>) {
    navigate({ ...state, focus: "", ...patch }, false);
  }
  function openPaper(id: string, line = "", focus = false) {
    const next = state.guide ? resumeReading(state, id, atlas) : focus ? { ...state, focus: id } : state;
    navigate({ ...next, paper: id, line }, !state.paper, focus ? next : undefined);
  }
  function closePaper() {
    // A shared paper URL has no preceding atlas entry. Close it in place.
    if (history.state?.openedPaper) history.back();
    else navigate(resumeReading(state, state.paper, atlas), false);
  }
  function locate(id: string) {
    navigate({ ...home, focus: id });
  }
  return { state, navigate, update, openPaper, closePaper, locate };
}

function readSaved() {
  try {
    const ids: unknown = JSON.parse(localStorage.getItem(storageKey) ?? "[]");
    if (Array.isArray(ids)) return new Set<string>(ids.filter(id => paperById.has(id)));
  } catch { /* The browser may restrict local storage. */ }
  return new Set<string>();
}
export function useSaved() {
  const [saved, setSaved] = useState(readSaved);
  const [temporary, setTemporary] = useState(false);
  useEffect(() => {
    const handle = (event: StorageEvent) => {
      if (event.key === storageKey || event.key === null) setSaved(readSaved());
    };
    window.addEventListener("storage", handle);
    return () => window.removeEventListener("storage", handle);
  }, []);
  function toggle(id: string) {
    const next = new Set(saved);
    if (next.has(id)) next.delete(id);
    else next.add(id);
    setSaved(next);
    try {
      localStorage.setItem(storageKey, JSON.stringify([...next]));
      setTemporary(false);
    } catch {
      setTemporary(true);
    }
  }
  return { saved, toggle, temporary };
}

export type Reader = ReturnType<typeof useReader>;
export type Saved = ReturnType<typeof useSaved>;
