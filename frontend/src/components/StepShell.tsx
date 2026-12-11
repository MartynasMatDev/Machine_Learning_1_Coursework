/**
 * Bendras žingsninių animacijų karkasas: valdymas (atgal / groti / pirmyn / iš pradžių), mini laikmatis iki
 * kito žingsnio, scena ir žingsnių sąrašas apačioje. Groti pradeda tik pasirodžius ekrane.
 */
import { useEffect, useRef, type ReactNode } from "react";
import { Button } from "@carbon/react";
import { CheckmarkFilled, ChevronLeft, ChevronRight, Pause, Play, Reset } from "@carbon/icons-react";
import { useStepper } from "./ModelAnimation";

export interface ShellStep {
  title: string;
  body: string;
  /** trumpas ženkliukas dešinėje (pvz. „−3“) */
  badge?: string;
}

export function StepShell({ steps, stepMs = 3800, className = "", head, stageKey, children, footer }: {
  steps: ShellStep[];
  stepMs?: number;
  className?: string;
  head?: (s: number) => ReactNode;
  /** scena perkuriama (su įėjimo animacija), kai pasikeičia šis raktas */
  stageKey?: (s: number) => string;
  children: (s: number) => ReactNode;
  footer?: ReactNode;
}) {
  const { stage: s, playing, setPlaying, go } = useStepper(steps.length, stepMs);
  const box = useRef<HTMLDivElement>(null);

  useEffect(() => {
    setPlaying(false);
    const el = box.current;
    if (!el || typeof IntersectionObserver === "undefined") return;
    const reduced = window.matchMedia("(prefers-reduced-motion: reduce)").matches;
    const io = new IntersectionObserver(([e]) => {
      if (e.isIntersecting) {
        if (!reduced) setPlaying(true);
        io.disconnect();
      }
    }, { threshold: 0.35 });
    io.observe(el);
    return () => io.disconnect();
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, []);

  return (
    <div className={`anim clean ${className}`} ref={box}>
      <div className="clean-head">
        {head?.(s)}
        <div className="row" style={{ gap: 0, marginLeft: "auto" }}>
          {/* mini laikmatis: kiek liko iki kito žingsnio (persikrauna kiekvienam žingsniui ir paleidus iš naujo) */}
          <span className={`step-timer${playing ? "" : " off"}`} title={playing ? "Iki kito žingsnio" : "Pauzė"} aria-hidden="true">
            <svg viewBox="0 0 20 20" key={`${s}-${playing}`}>
              <circle cx="10" cy="10" r="8" className="st-bg" />
              <circle cx="10" cy="10" r="8" className="st-fg" style={{ animationDuration: `${stepMs}ms` }} />
            </svg>
          </span>
          <Button kind="ghost" size="sm" hasIconOnly renderIcon={ChevronLeft} iconDescription="Ankstesnis" onClick={() => go(s - 1)} />
          <Button kind="ghost" size="sm" hasIconOnly renderIcon={playing ? Pause : Play} iconDescription={playing ? "Pauzė" : "Groti"} onClick={() => setPlaying(!playing)} />
          <Button kind="ghost" size="sm" hasIconOnly renderIcon={ChevronRight} iconDescription="Kitas" onClick={() => go(s + 1)} />
          <Button kind="ghost" size="sm" hasIconOnly renderIcon={Reset} iconDescription="Iš pradžių" onClick={() => { go(0); setPlaying(true); }} />
        </div>
      </div>

      <div className="clean-stage" key={stageKey ? stageKey(s) : s}>{children(s)}</div>
      {footer}

      <ol className="clean-steps">
        {steps.map((x, i) => (
          <li key={i} className={i === s ? "on" : i < s ? "done" : ""}>
            <button onClick={() => go(i)} aria-current={i === s ? "step" : undefined}>
              <span className="cs-n">{i < s ? <CheckmarkFilled size={16} /> : String(i + 1).padStart(2, "0")}</span>
              <span className="cs-t">{x.title}</span>
              {x.badge && <span className="cs-i">{x.badge}</span>}
            </button>
            {i === s && <p>{x.body}</p>}
          </li>
        ))}
      </ol>
    </div>
  );
}
