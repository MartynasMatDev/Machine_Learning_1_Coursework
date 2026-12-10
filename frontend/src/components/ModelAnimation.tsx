/**
 * Interaktyvios modelių veikimo animacijos.
 *  • NetworkAnimation — neuroninio tinklo schema: signalas teka per lentelės šaką, nuotraukų dėmesio sluoksnį
 *    ir galvą iki kainos. Paspaudus nuotrauką ji išjungiama ir dėmesio svoriai persiskirsto (softmax).
 *  • EnsembleAnimation — kiekvienas ansamblio narys prognozuoja, svoriai, svertinis vidurkis, segmento daugiklis.
 *    Paspaudus narį jis išjungiamas ir vidurkis perskaičiuojamas.
 * Skaičiai — iliustracija pavyzdiniam objektui (pagrindinio modelio atveju kaina — tikra jo prognozė).
 */
import { useEffect, useMemo, useState } from "react";
import { Button, ProgressIndicator, ProgressStep } from "@carbon/react";
import { ChevronLeft, ChevronRight, Pause, Play, Reset, View, ViewOff } from "@carbon/icons-react";
import { api, type ModelInfo, type PropertyInput } from "../lib/api";
import { EXAMPLE_PROPERTY, MEMBER_TEXT } from "../lib/content";
import { useI18n, type Lang } from "../lib/i18n";

type L = Record<Lang, string>;
interface Stage { title: L; body: L }

const STEP_MS = 2600;

/** Žingsnių valdymas: automatinis grojimas, pauzė, ankstesnis / kitas. */
function useStepper(n: number) {
  const reduced = typeof window !== "undefined" && window.matchMedia("(prefers-reduced-motion: reduce)").matches;
  const [stage, setStage] = useState(0);
  const [playing, setPlaying] = useState(!reduced);
  useEffect(() => {
    if (!playing) return;
    const id = window.setInterval(() => setStage((s) => (s + 1) % n), STEP_MS);
    return () => window.clearInterval(id);
  }, [playing, n]);
  useEffect(() => setStage((s) => Math.min(s, n - 1)), [n]);
  return { stage, playing, setPlaying, go: (i: number) => { setPlaying(false); setStage(((i % n) + n) % n); } };
}

function Controls({ stages, stepper }: { stages: Stage[]; stepper: ReturnType<typeof useStepper> }) {
  const { lang } = useI18n();
  const { stage, playing, setPlaying, go } = stepper;
  const L = lang === "lt";
  return (
    <div className="anim-controls">
      <div className="anim-scroll">
        <ProgressIndicator currentIndex={stage} spaceEqually onChange={(i: number) => go(i)} className="anim-steps">
          {stages.map((s, i) => <ProgressStep key={i} label={s.title[lang]} />)}
        </ProgressIndicator>
      </div>
      <div className="anim-bar">
        <div className="row" style={{ gap: 0 }}>
          <Button kind="ghost" size="sm" hasIconOnly renderIcon={ChevronLeft} iconDescription={L ? "Ankstesnis" : "Previous"} onClick={() => go(stage - 1)} />
          <Button kind="ghost" size="sm" hasIconOnly renderIcon={playing ? Pause : Play} iconDescription={playing ? (L ? "Pauzė" : "Pause") : (L ? "Groti" : "Play")}
            onClick={() => setPlaying(!playing)} />
          <Button kind="ghost" size="sm" hasIconOnly renderIcon={ChevronRight} iconDescription={L ? "Kitas" : "Next"} onClick={() => go(stage + 1)} />
          <Button kind="ghost" size="sm" hasIconOnly renderIcon={Reset} iconDescription={L ? "Iš pradžių" : "Restart"} onClick={() => { go(0); setPlaying(true); }} />
        </div>
        <p className="anim-text" aria-live="polite">
          <strong>{stages[stage].title[lang]}.</strong> {stages[stage].body[lang]}
        </p>
      </div>
    </div>
  );
}

// ------------------------------------------------------------------ pavyzdinio objekto prognozė (vieną kartą)
let examplePrice: Promise<number | null> | null = null;
function useExamplePrice(enabled: boolean) {
  const [price, setPrice] = useState<number | null>(null);
  useEffect(() => {
    if (!enabled) return;
    const body: PropertyInput = {
      location: EXAMPLE_PROPERTY.location, title: `${EXAMPLE_PROPERTY.bedrooms} Bedroom ${EXAMPLE_PROPERTY.kind}`,
      bedrooms: EXAMPLE_PROPERTY.bedrooms, bathrooms: EXAMPLE_PROPERTY.bathrooms, indoor: EXAMPLE_PROPERTY.indoor,
      outdoor: EXAMPLE_PROPERTY.outdoor, features: EXAMPLE_PROPERTY.features, description: EXAMPLE_PROPERTY.description,
    };
    examplePrice ??= api.predict(body).then((r) => r.prediction.price).catch(() => null);
    let alive = true;
    examplePrice.then((p) => alive && setPrice(p));
    return () => { alive = false; };
  }, [enabled]);
  return price;
}

// ------------------------------------------------------------------ neuroninis tinklas
const NN_STAGES: (Stage & { key: string })[] = [
  { key: "in", title: { lt: "Įvestis", en: "Input" }, body: {
    lt: "Objektas paverčiamas skaičiais: plotai ir kambariai, vietovės kainų statistikos, 145 žymos, aprašymo TF-IDF komponentės.",
    en: "The listing becomes numbers: areas and rooms, location price statistics, 145 tags, description TF-IDF components." } },
  { key: "tab", title: { lt: "Lentelės šaka", en: "Tabular branch" }, body: {
    lt: "Pilnai sujungti sluoksniai (512 → 256 neuronų) su BatchNorm ir SiLU sujungia požymius į vieną 256 skaičių vektorių.",
    en: "Fully connected layers (512 → 256 neurons) with BatchNorm and SiLU merge the features into one 256-number vector." } },
  { key: "img", title: { lt: "Dėmesys nuotraukoms", en: "Attention over photos" }, body: {
    lt: "Kiekviena nuotrauka → CLIP vektorius. Dėmesio sluoksnis kiekvienai suteikia svorį (stulpeliai) — kainai svarbiausios gauna daugiausia. Spustelėkite nuotrauką, kad ją išjungtumėte.",
    en: "Each photo → a CLIP vector. The attention layer gives each a weight (bars) — the most price-relevant get the most. Click a photo to switch it off." } },
  { key: "head", title: { lt: "Galva", en: "Head" }, body: {
    lt: "Abu vektoriai sujungiami (384) ir per 128 neuronų sluoksnį paverčiami vienu skaičiumi — log(kaina).",
    en: "Both vectors are concatenated (384) and a 128-neuron layer turns them into one number — log(price)." } },
  { key: "out", title: { lt: "Kaina", en: "Price" }, body: {
    lt: "exp(log kaina) → eurai. Tikroji prognozė — trijų tinklų (skirtingi seed'ai) vidurkis.",
    en: "exp(log price) → euros. The real prediction averages three networks (different seeds)." } },
];

const PHOTOS = [
  { lt: "fasadas", en: "exterior", logit: 0.5 },
  { lt: "svetainė", en: "living room", logit: 0.2 },
  { lt: "jūra", en: "sea view", logit: 1.7 },
  { lt: "vonia", en: "bathroom", logit: 0.8 },
];

function softmax(xs: number[], on: boolean[]) {
  const e = xs.map((x, i) => (on[i] ? Math.exp(x) : 0));
  const s = e.reduce((a, b) => a + b, 0) || 1;
  return e.map((v) => v / s);
}

export function NetworkAnimation({ images }: { images: boolean }) {
  const { lang, eur, num } = useI18n();
  const stages = useMemo(() => NN_STAGES.filter((s) => images || s.key !== "img"), [images]);
  const stepper = useStepper(stages.length);
  const key = stages[stepper.stage].key;
  const order = ["in", "tab", "img", "head", "out"];
  const reached = (k: string) => order.indexOf(key) >= order.indexOf(k);
  const [photoOn, setPhotoOn] = useState([true, true, true, true]);
  const w = softmax(PHOTOS.map((p) => p.logit), photoOn);
  const price = useExamplePrice(images);

  // geometrija
  const inputs = [
    { y: 40, lt: "Plotas, kambariai", en: "Area, rooms", v: "135 m² · 3" },
    { y: 92, lt: "Vieta", en: "Location", v: "Nueva Andalucía" },
    { y: 144, lt: "Žymos", en: "Tags", v: "Sea Views +4" },
    { y: 196, lt: "Aprašymas", en: "Description", v: "TF-IDF → 32" },
  ];
  const h1 = [40, 78, 116, 154, 192, 230].map((y) => ({ x: 330, y }));
  const h2 = [70, 115, 160, 205].map((y) => ({ x: 450, y }));
  const vec = [318, 358].map((y) => ({ x: 450, y }));
  const head = (images ? [150, 200, 250] : [100, 140, 180]).map((y) => ({ x: 600, y }));
  const out = { x: 730, y: images ? 172 : 112, w: 200, h: 56 };
  const att = { x: 300, y: 318, w: 110, h: 40 };
  const photo = (i: number) => ({ x: 20 + i * 62, y: 290, s: 40 });

  const on = {
    in: key === "in",
    tab: key === "tab",
    img: key === "img",
    head: key === "head",
    out: key === "out",
  };
  const edge = (x1: number, y1: number, x2: number, y2: number, active: boolean, k: string, opacity = 1) => (
    <line key={k} x1={x1} y1={y1} x2={x2} y2={y2} className={`edge${active ? " on" : ""}`} style={{ opacity: active ? opacity : undefined }} />
  );
  const node = (x: number, y: number, active: boolean, done: boolean, k: string, title?: string) => (
    <circle key={k} cx={x} cy={y} r={9} className={`neuron${active ? " on" : done ? " done" : ""}`}>{title && <title>{title}</title>}</circle>
  );

  return (
    <div className="anim">
      <div className="anim-scroll" tabIndex={0}>
      <svg viewBox={`0 0 960 ${images ? 440 : 260}`} className="anim-svg" role="img"
        aria-label={lang === "lt" ? "Neuroninio tinklo schema" : "Neural network diagram"}>
        {/* briaunos */}
        {inputs.flatMap((a, i) => h1.map((b, j) => edge(190, a.y + 18, b.x - 9, b.y, on.tab, `e1-${i}-${j}`)))}
        {h1.flatMap((a, i) => h2.map((b, j) => edge(a.x + 9, a.y, b.x - 9, b.y, on.tab, `e2-${i}-${j}`)))}
        {h2.flatMap((a, i) => head.map((b, j) => edge(a.x + 9, a.y, b.x - 9, b.y, on.head, `e3-${i}-${j}`)))}
        {images && PHOTOS.map((_, i) => {
          const p = photo(i);
          return edge(p.x + p.s / 2, p.y, att.x, att.y + att.h / 2, on.img && photoOn[i], `ep-${i}`, 0.35 + w[i] * 1.3);
        })}
        {images && vec.map((b, j) => edge(att.x + att.w, att.y + att.h / 2, b.x - 9, b.y, on.img, `ea-${j}`))}
        {images && vec.flatMap((a, i) => head.map((b, j) => edge(a.x + 9, a.y, b.x - 9, b.y, on.head, `ev-${i}-${j}`)))}
        {head.map((a, i) => edge(a.x + 9, a.y, out.x, out.y + out.h / 2, on.head || on.out, `eo-${i}`))}

        {/* įvestis */}
        {inputs.map((a) => (
          <g key={a.en} className={`box${on.in ? " on" : reached("in") ? " done" : ""}`}>
            <rect x={10} y={a.y} width={180} height={36} />
            <text x={20} y={a.y + 15} className="lbl">{a[lang]}</text>
            <text x={20} y={a.y + 29} className="val">{a.v}</text>
          </g>
        ))}
        <text x={330} y={18} className="cap" textAnchor="middle">512</text>
        <text x={450} y={48} className="cap" textAnchor="middle">256</text>
        <text x={600} y={head[0].y - 22} className="cap" textAnchor="middle">128</text>
        {h1.map((p, i) => node(p.x, p.y, on.tab, reached("tab"), `h1-${i}`))}
        {h2.map((p, i) => node(p.x, p.y, on.tab, reached("tab"), `h2-${i}`))}
        {head.map((p, i) => node(p.x, p.y, on.head, reached("head"), `hd-${i}`))}

        {/* nuotraukų šaka */}
        {images && (
          <>
            {PHOTOS.map((ph, i) => {
              const p = photo(i);
              const hgt = on.img || reached("img") ? w[i] * 70 : 0;
              return (
                <g key={ph.en} className={`photo${photoOn[i] ? "" : " off"}${on.in || on.img ? " on" : ""}`} role="button" tabIndex={0}
                  aria-pressed={photoOn[i]} aria-label={ph[lang]}
                  onClick={() => setPhotoOn((o) => { const n = [...o]; n[i] = !n[i]; return n.some(Boolean) ? n : o; })}
                  onKeyDown={(e) => { if (e.key === "Enter" || e.key === " ") { e.preventDefault(); (e.currentTarget as SVGGElement).dispatchEvent(new MouseEvent("click", { bubbles: true })); } }}>
                  <rect x={p.x} y={p.y} width={p.s} height={p.s} />
                  <path d={`M${p.x + 6} ${p.y + 32} l9 -11 l7 7 l5 -5 l7 9 z`} className="ph-icon" />
                  <circle cx={p.x + 29} cy={p.y + 11} r={4} className="ph-icon" />
                  <rect x={p.x + 8} y={p.y + p.s + 6} width={24} height={hgt} className="att-bar" />
                  <text x={p.x + p.s / 2} y={p.y + p.s + 16 + hgt} className="val" textAnchor="middle">
                    {photoOn[i] && (on.img || reached("img")) ? `${num(w[i] * 100, 0)} %` : ""}
                  </text>
                  <text x={p.x + p.s / 2} y={432} className="lbl tiny" textAnchor="middle">{ph[lang]}</text>
                  <title>{ph[lang]}</title>
                </g>
              );
            })}
            <g className={`box${on.img ? " on" : reached("img") ? " done" : ""}`}>
              <rect x={att.x} y={att.y} width={att.w} height={att.h} />
              <text x={att.x + 10} y={att.y + 17} className="lbl">{lang === "lt" ? "Dėmesys" : "Attention"}</text>
              <text x={att.x + 10} y={att.y + 31} className="val">gated MIL</text>
            </g>
            <text x={450} y={300} className="cap" textAnchor="middle">128</text>
            {vec.map((p, i) => node(p.x, p.y, on.img, reached("img"), `v-${i}`))}
          </>
        )}

        {/* išvestis */}
        <g className={`box out${on.out ? " on" : ""}`}>
          <rect x={out.x} y={out.y} width={out.w} height={out.h} />
          <text x={out.x + 14} y={out.y + 21} className="lbl">{lang === "lt" ? "Kaina" : "Price"}</text>
          <text x={out.x + 14} y={out.y + 44} className="big">
            {on.out ? (images && price ? eur(price) : "exp(ŷ) €") : on.head ? "log(ŷ)" : "…"}
          </text>
        </g>
      </svg>
      </div>
      <Controls stages={stages} stepper={stepper} />
    </div>
  );
}

// ------------------------------------------------------------------ ansamblis
const ENS_STAGES: Stage[] = [
  { title: { lt: "Nariai prognozuoja", en: "Members predict" }, body: {
    lt: "Kiekvienas modelis (medžiai, KNN, neuroniniai tinklai) atskirai prognozuoja to paties objekto kainą.",
    en: "Every model (trees, KNN, neural networks) predicts the same listing's price on its own." } },
  { title: { lt: "Svoriai", en: "Weights" }, body: {
    lt: "Svoriai parinkti pagal kryžminės validacijos prognozes — tiksliau papildantys modeliai gauna daugiau. Spustelėkite narį, kad pamatytumėte, ką jis daro; akies mygtuku jį galima išjungti.",
    en: "Weights are fitted on cross-validation predictions — models that add the most get more. Click a member to see what it does; the eye button switches it off." } },
  { title: { lt: "Svertinis vidurkis", en: "Weighted average" }, body: {
    lt: "Log-prognozės sudedamos su svoriais: klaidos, kurias daro skirtingi modeliai, dalinai panaikina viena kitą.",
    en: "Log predictions are summed with the weights: errors made by different models partly cancel out." } },
  { title: { lt: "Daugiklis", en: "Multiplier" }, body: {
    lt: "Paskutinis žingsnis — segmento (čia: butai) arba bendras daugiklis, ištaisantis sisteminį poslinkį.",
    en: "Last, a segment (here: apartments) or global multiplier corrects the systematic bias." } },
];

const OFFSETS = [-0.06, 0.05, 0.09, -0.03, 0.06, -0.08, 0.02, 0.07, -0.04, 0.01];

export function EnsembleAnimation({ m }: { m: ModelInfo }) {
  const { lang, eur, num } = useI18n();
  const stepper = useStepper(ENS_STAGES.length);
  const s = stepper.stage;
  const members = (m.components ?? []).slice(0, 8);
  const [off, setOff] = useState<Set<string>>(new Set());
  const [sel, setSel] = useState(members[0]?.name ?? "");
  const BASE = 520_000;
  const preds = members.map((_, i) => BASE * (1 + OFFSETS[i % OFFSETS.length]));
  const active = members.map((c) => !off.has(c.name));
  const wsum = members.reduce((a, c, i) => a + (active[i] ? c.weight : 0), 0) || 1;
  const avg = Math.exp(members.reduce((a, c, i) => a + (active[i] ? (c.weight / wsum) * Math.log(preds[i]) : 0), 0));
  const mult = m.segment_multipliers?.butai ?? m.global_multiplier ?? 1;
  const max = Math.max(...preds) * 1.05;
  const toggle = (name: string) => setOff((o) => {
    const n = new Set(o);
    if (n.has(name)) n.delete(name); else if (n.size < members.length - 1) n.add(name);
    return n;
  });

  return (
    <div className="anim">
      <div className="ens">
        <div className="ens-members">
          {members.map((c, i) => (
            <div key={c.name} className={`ens-row${active[i] ? "" : " off"}${sel === c.name ? " sel" : ""}${s === 0 ? " pulse" : ""}`} style={{ animationDelay: `${i * 120}ms` }}>
              <button className="ens-main" onClick={() => setSel(c.name)} aria-pressed={sel === c.name}
                aria-label={`${c.name}: ${MEMBER_TEXT[c.name]?.kind[lang] ?? ""}`}>
                <code>{c.name}</code>
                <span className="ens-track">
                  <span className={`ens-bar${c.name.startsWith("nn_") ? " nn" : ""}`}
                    style={{ width: `${(100 * preds[i]) / max}%`, opacity: s >= 1 ? 0.25 + 0.75 * Math.min(1, (c.weight / wsum) * 3) : 1 }} />
                </span>
                <span className="ens-val">{eur(preds[i], true)}</span>
                <span className={`ens-w${s >= 1 ? " show" : ""}`}>{active[i] ? `×${num((c.weight / wsum) * 100, 0)} %` : "—"}</span>
              </button>
              <button className="ens-toggle" onClick={() => toggle(c.name)} aria-pressed={!active[i]}
                title={active[i] ? (lang === "lt" ? "Išjungti" : "Switch off") : (lang === "lt" ? "Įjungti" : "Switch on")}
                aria-label={`${active[i] ? (lang === "lt" ? "Išjungti" : "Switch off") : (lang === "lt" ? "Įjungti" : "Switch on")} ${c.name}`}>
                {active[i] ? <View size={16} /> : <ViewOff size={16} />}
              </button>
            </div>
          ))}
          {(() => {
            const i = members.findIndex((c) => c.name === sel);
            const c = members[i];
            const txt = MEMBER_TEXT[sel];
            const cv = m.experiments?.find((e) => e.exp === sel)?.MAPE;
            if (!c) return null;
            return (
              <div className="ens-info" aria-live="polite">
                <div className="row" style={{ justifyContent: "space-between" }}>
                  <span><code>{c.name}</code>{txt && <span className="helper"> · {txt.kind[lang]}</span>}</span>
                  <span className="helper">
                    {lang === "lt" ? "svoris" : "weight"} {num(c.weight * 100, 0)} %{cv != null && ` · CV MAPE ${num(cv, 2)} %`}
                  </span>
                </div>
                <p>{txt ? txt.body[lang] : (lang === "lt" ? "Aprašymo nėra." : "No description.")}</p>
              </div>
            );
          })()}
        </div>
        <div className="ens-flow">
          <div className={`ens-box${s === 2 ? " on" : s > 2 ? " done" : ""}`}>
            <span className="lbl">{lang === "lt" ? "Svertinis vidurkis" : "Weighted average"}</span>
            <span className="big">{s >= 2 ? eur(avg) : "…"}</span>
          </div>
          <span className="ens-arrow" aria-hidden="true">→</span>
          <div className={`ens-box${s === 3 ? " on" : ""}`}>
            <span className="lbl">{lang === "lt" ? "Daugiklis" : "Multiplier"}</span>
            <span className="big">{s >= 3 ? `×${num(mult, 2)}` : "…"}</span>
          </div>
          <span className="ens-arrow" aria-hidden="true">→</span>
          <div className={`ens-box out${s === 3 ? " on" : ""}`}>
            <span className="lbl">{lang === "lt" ? "Kaina" : "Price"}</span>
            <span className="big">{s >= 3 ? eur(avg * mult) : "…"}</span>
          </div>
        </div>
      </div>
      <p className="helper">{lang === "lt" ? "Narių prognozės — iliustracija pavyzdiniam objektui; svoriai ir daugiklis — tikri." : "Member predictions are illustrative for an example listing; weights and multiplier are real."}</p>
      <Controls stages={ENS_STAGES} stepper={stepper} />
    </div>
  );
}
