import { useSyncExternalStore } from "react";

export function useMedia(query: string) {
  return useSyncExternalStore(notify => {
    const media = matchMedia(query);
    media.addEventListener("change", notify);
    return () => media.removeEventListener("change", notify);
  }, () => matchMedia(query).matches);
}
// Wide screens keep the map or list beside the open paper.
export const DOCKED = "(min-width: 1200px) and (min-height: 560px)";
