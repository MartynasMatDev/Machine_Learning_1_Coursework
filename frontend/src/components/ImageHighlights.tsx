import type { ImageHighlights } from "../lib/api";
import { imageFeatureLabel } from "../lib/content";
import { useI18n } from "../lib/i18n";
import { C } from "./charts";

const PALETTE = [C.blue, C.purple, C.teal, C.magenta];

export function ImageHighlightsView({ h }: { h: ImageHighlights }) {
  const { lang, num } = useI18n();
  const label = (k: string) => imageFeatureLabel(`clip_${k}_max`, lang).replace(/ \(max\)$/, "");
  const rooms = [...h.rooms].sort((a, b) => b.share - a.share);
  const top = rooms.slice(0, 4);
  const rest = rooms.slice(4).reduce((s, r) => s + r.share, 0);
  return (
    <div className="hl">
      <div className="stack" style={{ gap: "0.75rem" }}>
        {h.objects.map((o) => (
          <div key={o.key} className="hl-obj">
            <span>{label(o.key)}</span>
            <span className="meter" aria-hidden="true">
              <span style={{ width: `${o.percentile}%` }} />
            </span>
            <span className="hl-val">{lang === "lt" ? `ryškiau nei ${num(o.percentile, 0)} %` : `above ${num(o.percentile, 0)} %`}</span>
          </div>
        ))}
      </div>
      {rooms.length > 0 && (
        <div className="stack" style={{ gap: "0.5rem" }}>
          <span className="helper">{lang === "lt" ? "Nuotraukų sudėtis" : "Photo mix"}</span>
          <div className="stackbar" role="img" aria-label={top.map((r) => `${label(r.key)} ${num(r.share * 100, 0)} %`).join(", ")}>
            {top.map((r, i) => <span key={r.key} style={{ flexGrow: r.share, background: PALETTE[i] }} />)}
            {rest > 0 && <span style={{ flexGrow: rest, background: "#c6c6c6" }} />}
          </div>
          <div className="legend">
            {top.map((r, i) => (
              <span key={r.key}><i style={{ background: PALETTE[i] }} />{label(r.key)} {num(r.share * 100, 0)} %</span>
            ))}
            {rest > 0 && <span><i style={{ background: "#c6c6c6" }} />{lang === "lt" ? "kita" : "other"} {num(rest * 100, 0)} %</span>}
          </div>
        </div>
      )}
    </div>
  );
}
