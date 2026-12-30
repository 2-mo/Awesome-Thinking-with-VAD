import { useEffect, useRef, useState } from "react";
import type { ReactNode } from "react";
import { Icon } from "./Icons";
import type { IconName } from "./Icons";
import type { Saved } from "../useReader";
import type { PaperIndex } from "../atlas";

export function SaveButton({ paper, store, label = false }: { paper: PaperIndex; store: Saved; label?: boolean }) {
  const active = store.saved.has(paper.id);
  const text = active ? "取消收藏" : "收藏";
  return <button type="button" aria-pressed={active} className={label ? "tool" : "icon-button"}
    onClick={() => store.toggle(paper.id)} title={text} aria-label={`${text} ${paper.shortTitle}`}>
    <Icon name="saved" fill={active} />{label && <span>{active ? "已收藏" : "收藏"}</span>}
  </button>;
}

export function CopyButton({ text, label, icon = "copy", simple = false }: {
  text: string; label: string; icon?: IconName; simple?: boolean;
}) {
  const [status, setStatus] = useState<"ready" | "done" | "manual">("ready");
  const manual = useRef<HTMLTextAreaElement>(null);
  useEffect(() => {
    if (status === "manual") manual.current?.select();
    if (status !== "done") return;
    const id = window.setTimeout(() => setStatus("ready"), 1800);
    return () => window.clearTimeout(id);
  }, [status]);
  async function copy() {
    try {
      await navigator.clipboard.writeText(text);
      setStatus("done");
    } catch { setStatus("manual"); }
  }
  return <>
    <button type="button" className={simple ? "icon-button" : "tool"} onClick={copy}
      aria-label={status === "done" ? "已复制" : label} title={status === "done" ? "已复制" : label}>
      <Icon name={status === "done" ? "check" : icon} />
      {!simple && <span aria-live="polite">{status === "done" ? "已复制" : label}</span>}
    </button>
    {status === "manual" && <div className="manual-copy">
      <label>请手动复制<textarea readOnly ref={manual} value={text} onFocus={e => e.target.select()} /></label>
      <button type="button" onClick={() => setStatus("ready")}>完成</button>
    </div>}
  </>;
}

export function Popover({ label, name, count = 0, children, compact = false, disabled = false }: {
  label: string; name: IconName; count?: number; compact?: boolean; disabled?: boolean;
  children: (close: () => void) => ReactNode;
}) {
  const [open, setOpen] = useState(false);
  const wrap = useRef<HTMLDivElement>(null);
  const button = useRef<HTMLButtonElement>(null);
  const close = () => { setOpen(false); button.current?.focus({ preventScroll: true }); };
  useEffect(() => {
    if (!open) return;
    const away = (e: Event) => {
      if (!wrap.current?.contains(e.target as Node)) setOpen(false);
    };
    const escape = (e: KeyboardEvent) => {
      if (e.key === "Escape") { e.stopPropagation(); close(); }
    };
    document.addEventListener("pointerdown", away);
    document.addEventListener("focusin", away);
    document.addEventListener("keydown", escape, true);
    return () => {
      document.removeEventListener("pointerdown", away);
      document.removeEventListener("focusin", away);
      document.removeEventListener("keydown", escape, true);
    };
  }, [open]);
  return <div className="popover" ref={wrap}>
    <button type="button" className={compact ? "icon-button" : "tool"} aria-expanded={open}
      disabled={disabled} title={label} ref={button} onClick={() => setOpen(!open)} aria-label={label}>
      <Icon name={name} />{!compact && <span>{label}</span>}{count > 0 && <b>{count}</b>}
    </button>
    {open && <div className={`pop-panel panel-${name}`}>{children(close)}</div>}
  </div>;
}

export function Empty({ title, children }: { title: string; children?: ReactNode }) {
  return <div className="empty">
    <Icon name="route" size={32} /><strong>{title}</strong>{children}
  </div>;
}
