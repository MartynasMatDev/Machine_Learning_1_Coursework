import type { ColorGroup, ColorPalette } from "../lib/api";
import { useI18n } from "../lib/i18n";

// Spalvų grupės — tos pačios kaip models/img_colors.py (color_group)
const GROUPS: { key: ColorGroup; color: string; lt: string; en: string }[] = [
  { key: "blue", color: "#1192e8", lt: "mėlyna (jūra, baseinas, dangus)", en: "blue (sea, pool, sky)" },
  { key: "green", color: "#24a148", lt: "žalia (sodas)", en: "green (garden)" },
  { key: "white", color: "#f4f4f4", lt: "balta", en: "white" },
  { key: "warm", color: "#c46a3a", lt: "šilta (medis, terakota)", en: "warm (wood, terracotta)" },
  { key: "gray", color: "#8d8d8d", lt: "pilka", en: "grey" },
  { key: "dark", color: "#262626", lt: "tamsi", en: "dark" },
];
const GROUP_LABEL = Object.fromEntries(GROUPS.map((g) => [g.key, g]));
const OUTLINE = "inset 0 0 0 1px rgba(0,0,0,0.15)";

export function ColorPaletteView({ p, thumbs }: { p: ColorPalette; thumbs: string[] }) {
  const { lang, num } = useI18n();
  const pc = (v: number) => `${num(v * 100, 0)} %`;
  const groupName = (g: ColorGroup | null) => (g ? GROUP_LABEL[g][lang === "lt" ? "lt" : "en"].split(" (")[0] : lang === "lt" ? "nepriskirta" : "unassigned");
  const assigned = GROUPS.reduce((s, g) => s + (p.groups[g.key] ?? 0), 0);
  const other = Math.max(0, 1 - assigned);

  return (
    <div className="stack" style={{ gap: "1.25rem" }}>
      {p.images.map((im) => (
        <div key={im.index} style={{ display: "grid", gridTemplateColumns: "3.5rem 1fr", gap: "0.75rem", alignItems: "center" }}>
          <div className="thumb" style={{ width: "3.5rem" }}>
            {thumbs[im.index] && <img src={thumbs[im.index]} alt={im.name ?? `#${im.index + 1}`} />}
          </div>
          <div className="stack" style={{ gap: "0.375rem", minWidth: 0 }}>
            <div className="stackbar" style={{ height: "1.75rem" }} role="img"
              aria-label={im.swatches.map((s) => `${s.hex} ${pc(s.share)}`).join(", ")}>
              {im.swatches.map((s, i) => (
                <span key={i} title={`${s.hex} · ${pc(s.share)} · ${groupName(s.group)}`}
                  style={{ flexGrow: s.share, background: s.hex, boxShadow: OUTLINE }} />
              ))}
            </div>
            <div className="legend">
              {im.swatches.map((s, i) => (
                <span key={i}><i style={{ background: s.hex, boxShadow: OUTLINE }} />
                  <code>{s.hex}</code> {pc(s.share)} · {groupName(s.group)}</span>
              ))}
            </div>
          </div>
        </div>
      ))}

      <div className="stack" style={{ gap: "0.5rem" }}>
        <span className="helper">{lang === "lt" ? "Objekto vidurkis (modelio požymiai col_*_mean)" : "Property average (model features col_*_mean)"}</span>
        <div className="stackbar" role="img"
          aria-label={GROUPS.map((g) => `${groupName(g.key)} ${pc(p.groups[g.key] ?? 0)}`).join(", ")}>
          {GROUPS.filter((g) => (p.groups[g.key] ?? 0) > 0).map((g) => (
            <span key={g.key} style={{ flexGrow: p.groups[g.key], background: g.color, boxShadow: OUTLINE }} />
          ))}
          {other > 0.005 && <span style={{ flexGrow: other, background: "#e0e0e0" }} />}
        </div>
        <div className="legend">
          {GROUPS.map((g) => (
            <span key={g.key}><i style={{ background: g.color, boxShadow: OUTLINE }} />{g[lang === "lt" ? "lt" : "en"]} {pc(p.groups[g.key] ?? 0)}</span>
          ))}
          {other > 0.005 && <span><i style={{ background: "#e0e0e0" }} />{groupName(null)} {pc(other)}</span>}
        </div>
        {p.brightness != null && (
          <span className="helper">
            {lang === "lt" ? "Šviesumas" : "Brightness"} {pc(p.brightness)} · {lang === "lt" ? "sodrumas" : "saturation"} {pc(p.saturation ?? 0)}
            {" · "}{lang === "lt" ? "kontrastas" : "contrast"} {num(p.contrast ?? 0, 2)}
          </span>
        )}
        {p.max_images != null && p.n_images > p.max_images && (
          <span className="helper">
            {lang === "lt" ? `Spalvoms naudojamos pirmos ${p.max_images} nuotraukos iš ${p.n_images}.`
              : `Colours use the first ${p.max_images} of ${p.n_images} photos.`}
          </span>
        )}
      </div>
    </div>
  );
}
