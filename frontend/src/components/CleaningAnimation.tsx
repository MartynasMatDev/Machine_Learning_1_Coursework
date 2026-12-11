/**
 * Interaktyvi duomenų valymo animacija: tikros eilutės iš data/raw/properties.csv virsta lentele,
 * kuri kiekvienu žingsniu tampa švaresnė (models/prepare.py logika). Apačioje — žingsnių sąrašas.
 */
import { StepShell } from "./StepShell";

const STEPS: { title: string; body: string; issues: number }[] = [
  { title: "Neapdorotas CSV", issues: 0,
    body: "properties.csv be antraštės: 9 laukai per kablelį, kainos su „€“ ir tūkstančių kableliais, trūkstamos reikšmės — „NA“. Iš viso 12 086 eilutės; čia — 10 tikrų pavyzdžių." },
  { title: "Lentelė", issues: 0,
    body: "Eilutės suskaidomos į stulpelius: reference, location, price, title, bedrooms, bathrooms, indoor, outdoor (+ features). Raudonai pažymėta tai, ką reikės ištaisyti." },
  { title: "Kainos → skaičiai", issues: 10,
    body: "„€1,995,000“ → 1 995 000, „NA“ → trūkstama reikšmė (—). Visi skaitiniai laukai paverčiami skaičiais." },
  { title: "Stulpelių poslinkio pataisa", issues: 3,
    body: "1 711 objektų be „N Bedroom“ pavadinime (sklypai, komercinės patalpos, parkingai) turi pasislinkusius laukus: plotas įrašytas į miegamųjų stulpelį. Reikšmės perkeliamos į vietą, miegamieji = 0." },
  { title: "Netinkami įrašai", issues: 2,
    body: "Šalinami objektai be kainos arba pigesni nei 10 000 € ir pasikartojančios nuorodos (reference): iš viso −64 eilutės, lieka 12 022." },
  { title: "Tipas ir plotai", issues: 1,
    body: "Iš pavadinimo nustatomas tipas (apartment, villa, plot …). Pastato ir sklypo plotai atskiriami: sklypui vienintelis skaičius yra sklypo plotas; trūkstami plotai užpildomi iš aprašymo." },
  { title: "Triukšmo žymė", issues: 1,
    body: "18 neįtikėtinų įrašų (> 30 kambarių, kaina už m² < 250 € ar > 40 000 €, gyvenamasis < 30 000 €) pažymimi ir pašalinami tik iš mokymo — test rinkinys nekeičiamas." },
  { title: "Dublikatų grupės", issues: 1,
    body: "Tas pats objektas, įkeltas kelis kartus (vieta + plotai + kambariai + ≈ kaina), sujungiamas į grupę — 257 tokios grupės. Grupė visada patenka į tą pačią dalį, kad test objektas nebūtų „matytas“ mokyme." },
  { title: "Tikslas ir padalijimas", issues: 1,
    body: "Tikslas — log(kaina), nes kainos labai asimetriškos. 15 % grupių (1 799 objektai) → test, likusios → 5 fold'ai kryžminei validacijai." },
  { title: "Galutiniai duomenys", issues: 0,
    body: "Švari lentelė data/processed/base.parquet: 12 022 objektai, visi laukai — skaičiai, nustatytas tipas, atskirti pastato ir sklypo plotai, triukšmo žymė, dublikatų grupė ir dalis (fold / test). Iš jos toliau gaunami tinklo požymiai." },
];
const TOTAL_ISSUES = STEPS.reduce((s, x) => s + x.issues, 0);
const S = { CSV: 0, TABLE: 1, NUM: 2, SHIFT: 3, REMOVE: 4, TYPE: 5, NOISE: 6, GROUP: 7, SPLIT: 8, FINAL: 9 };

interface Row {
  id: string; ref: string; loc: string; price: string; title: string;
  bed: string; bath: string; indoor: string; outdoor: string; feats: string;
  /** po poslinkio pataisos */
  shift?: Partial<Record<"bed" | "bath" | "indoor" | "outdoor", string>>;
  type?: string; built?: number | null; plot?: number | null; part?: string;
  remove?: string; noise?: string; group?: number;
}

// Tikros eilutės iš data/raw/properties.csv ir jų reikšmės data/processed/base.parquet.
const ROWS: Row[] = [
  { id: "a", ref: "R126116", loc: "Nueva Andalucía", price: "€450,000", title: "3 Bedroom Apartment", bed: "3", bath: "2", indoor: "120", outdoor: "NA",
    feats: "Close to Shops|Electricity…", type: "apartment", built: 120, plot: null, part: "Fold 2" },
  { id: "b", ref: "R1954860", loc: "Mijas", price: "€1,995,000", title: "5 Bedroom Detached Villa", bed: "5", bath: "4", indoor: "470", outdoor: "2100",
    feats: "Mountain Views|Private Garden…", type: "villa", built: 470, plot: 2100, part: "Test" },
  { id: "c", ref: "R127293", loc: "La Mairena", price: "€500,000", title: "Plot", bed: "3470", bath: "NA", indoor: "NA", outdoor: "NA",
    feats: "Mountain Views|Private Garden…", shift: { bed: "0", indoor: "3470" }, type: "plot", built: null, plot: 3470, part: "Fold 2" },
  { id: "d", ref: "R1932725", loc: "Torremolinos", price: "€349,000", title: "Commercial Property", bed: "200", bath: "NA", indoor: "NA", outdoor: "NA",
    feats: "Close to Shops|Urban Views…", shift: { bed: "0", indoor: "200" }, type: "commercial", built: 200, plot: null, part: "Fold 0" },
  { id: "e", ref: "R4083079", loc: "Casares", price: "€4,500", title: "Parking", bed: "0", bath: "19", indoor: "NA", outdoor: "NA",
    feats: "", shift: { bed: "0", bath: "0", indoor: "19" }, remove: "kaina < 10 000 €" },
  { id: "f", ref: "R2751287", loc: "Benahavís", price: "€470,000", title: "2 Bedroom Apartment", bed: "2", bath: "2", indoor: "120", outdoor: "NA",
    feats: "Private Garden|Electricity…", type: "apartment", built: 120, plot: null, part: "Fold 0" },
  { id: "g", ref: "R2751287", loc: "Benahavís", price: "€470,000", title: "2 Bedroom Apartment", bed: "2", bath: "2", indoor: "120", outdoor: "NA",
    feats: "Private Garden|Electricity…", remove: "ta pati nuoroda dar kartą" },
  { id: "h", ref: "R1971018", loc: "Málaga", price: "€9,500,000", title: "64 Bedroom Other", bed: "64", bath: "0", indoor: "5367", outdoor: "35209",
    feats: "Mountain Views|Private Garden…", type: "other", built: 5367, plot: 35209, part: "— (triukšmas)", noise: "64 miegamieji > 30" },
  { id: "i", ref: "R121767", loc: "Puerto Banús", price: "€470,000", title: "2 Bedroom Apartment", bed: "2", bath: "2", indoor: "95", outdoor: "NA",
    feats: "Close to Shops|Electricity…", type: "apartment", built: 95, plot: null, part: "Fold 3", group: 9 },
  { id: "j", ref: "R3931714", loc: "Puerto Banús", price: "€468,000", title: "2 Bedroom Apartment", bed: "2", bath: "2", indoor: "95", outdoor: "NA",
    feats: "Close to Shops|Street Views…", type: "apartment", built: 95, plot: null, part: "Fold 3", group: 9 },
];

type Cls = "bad" | "fix" | "new" | "muted" | undefined;
interface Cell { v: string; cls?: Cls }
interface Col { key: string; label: string; num?: boolean; isNew?: boolean }

const nf = new Intl.NumberFormat("lt-LT");
const priceNum = (p: string) => Number(p.replace(/[^\d]/g, ""));
const fmtNum = (v: number | null | undefined) => (v == null ? "—" : nf.format(v));

function columns(s: number): Col[] {
  const cols: Col[] = [
    { key: "ref", label: "reference" },
    { key: "loc", label: "location" },
    { key: "price", label: s >= S.NUM ? "kaina, €" : "price", num: true },
  ];
  if (s < S.SPLIT) cols.push({ key: "title", label: "title" });   // paskutiniame žingsnyje tipas jau pakeičia pavadinimą
  if (s >= S.TYPE) cols.push({ key: "type", label: "tipas", isNew: s === S.TYPE });
  cols.push({ key: "bed", label: s >= S.NUM ? "mieg." : "bedrooms", num: true }, { key: "bath", label: s >= S.NUM ? "vonios" : "bathrooms", num: true });
  if (s >= S.TYPE) cols.push({ key: "built", label: "pastato m²", num: true, isNew: s === S.TYPE }, { key: "plot", label: "sklypo m²", num: true, isNew: s === S.TYPE });
  else cols.push({ key: "indoor", label: "indoor", num: true }, { key: "outdoor", label: "outdoor", num: true });
  if (s >= S.SPLIT) cols.push({ key: "log", label: "log(kaina)", num: true, isNew: s === S.SPLIT }, { key: "part", label: "dalis", isNew: s === S.SPLIT });
  return cols;
}

function cell(r: Row, key: string, s: number): Cell {
  const shifted = !!r.shift;
  const raw = (k: "bed" | "bath" | "indoor" | "outdoor") => {
    const after = s >= S.SHIFT && r.shift && k in r.shift ? r.shift[k]! : s >= S.SHIFT && r.shift ? "NA" : r[k];
    const v = s >= S.NUM && after === "NA" ? "—" : after;
    const changed = s === S.SHIFT && shifted && after !== r[k];
    const bad = s >= S.TABLE && s < S.SHIFT && shifted && k === "bed";
    const noise = s === S.NOISE && r.noise && k === "bed";
    return { v: s >= S.NUM && v !== "—" ? nf.format(Number(v)) : v, cls: changed ? "fix" : bad || noise ? "bad" : v === "NA" || v === "—" ? "muted" : undefined } as Cell;
  };
  switch (key) {
    case "ref": return { v: r.ref, cls: r.id === "g" && s >= S.TABLE && s <= S.REMOVE ? "bad" : undefined };
    case "loc": return { v: r.loc };
    case "price":
      if (s < S.NUM) return { v: r.price, cls: s === S.TABLE ? "bad" : undefined };
      return { v: nf.format(priceNum(r.price)), cls: r.remove === "kaina < 10 000 €" && s <= S.REMOVE ? "bad" : s === S.NUM ? "fix" : undefined };
    case "title": return { v: r.title };
    case "type": return { v: r.type ?? "", cls: s === S.TYPE ? "new" : undefined };
    case "bed": case "bath": case "indoor": case "outdoor": return raw(key);
    case "built": return { v: fmtNum(r.built), cls: s === S.TYPE && r.type === "plot" ? "fix" : r.built == null ? "muted" : s === S.TYPE ? "new" : undefined };
    case "plot": return { v: fmtNum(r.plot), cls: s === S.TYPE && r.type === "plot" ? "fix" : r.plot == null ? "muted" : s === S.TYPE ? "new" : undefined };
    case "log": return { v: Math.log(priceNum(r.price)).toFixed(2).replace(".", ","), cls: "new" };
    case "part": return { v: r.part ?? "", cls: r.noise ? "muted" : "new" };
  }
  return { v: "" };
}

function rowState(r: Row, s: number): { hidden?: boolean; removed?: boolean; note?: string; tone?: "bad" | "warn" | "group" } {
  if (r.remove && s > S.REMOVE) return { hidden: true };
  if (s === S.FINAL) return {};                                   // galutinė lentelė — be žymėjimų
  if (r.remove && s === S.REMOVE) return { removed: true, note: `šalinama: ${r.remove}`, tone: "bad" };
  if (r.noise && s >= S.NOISE) return { note: `triukšmas: ${r.noise} → ne mokymui`, tone: "warn" };
  if (r.group && s >= S.GROUP) return { note: `grupė #${r.group}: tas pats butas → ta pati dalis`, tone: "group" };
  return {};
}

/** Neapdorotas CSV: balta „teksto rengyklė“, paryškinti tik laukų skirtukai (kableliai). */
function CsvView() {
  return (
    <pre className="csv" aria-label="Neapdorotos CSV eilutės">
      {ROWS.map((r) => {
        const fields = [r.ref, `"${r.loc}, Costa del Sol"`, `"${r.price}"`, r.title, r.bed, r.bath, r.indoor, r.outdoor, r.feats];
        return (
          <div key={r.id} className="csv-line">
            {fields.map((f, i) => (
              <span key={i}>{i > 0 && <b className="c-comma">,</b>}{f}</span>
            ))}
          </div>
        );
      })}
    </pre>
  );
}

function TableView({ s }: { s: number }) {
  const cols = columns(s);
  return (
    <div className="clean-scroll" tabIndex={0}>
      {s === S.FINAL && <p className="clean-final">✓ data/processed/base.parquet — 12 022 objektai, paruošta požymiams</p>}
      <table className={`clean-table${s === S.FINAL ? " final" : ""}`}>
        <thead>
          <tr>
            {cols.map((c) => <th key={c.key} className={`${c.num ? "num" : ""}${c.isNew ? " new" : ""}`}>{c.label}</th>)}
          </tr>
        </thead>
        <tbody>
          {ROWS.map((r) => {
            const st = rowState(r, s);
            if (st.hidden) return null;
            return [
              <tr key={r.id} className={`${st.removed ? "removed" : ""}${st.tone ? ` tone-${st.tone}` : ""}`}>
                {cols.map((c) => {
                  const c0 = cell(r, c.key, s);
                  const x = s === S.FINAL && c0.cls !== "muted" ? { v: c0.v } : c0;
                  return <td key={c.key + s} className={`${c.num ? "num" : ""}${x.cls ? ` c-${x.cls}` : ""}`}>{x.v}</td>;
                })}
              </tr>,
              st.note ? (
                <tr key={r.id + "-n"} className={`note tone-${st.tone}`}><td colSpan={cols.length}>↳ {st.note}</td></tr>
              ) : null,
            ];
          })}
        </tbody>
      </table>
    </div>
  );
}

const SHELL_STEPS = STEPS.map((x) => ({ title: x.title, body: x.body, badge: x.issues > 0 ? `−${x.issues}` : undefined }));

export function CleaningAnimation() {
  return (
    <StepShell steps={SHELL_STEPS} stageKey={(s) => (s === S.CSV ? "csv" : "table")}
      head={(s) => {
        const left = STEPS.slice(s + 1).reduce((a, x) => a + x.issues, 0);
        const clean = Math.round(100 * (1 - left / TOTAL_ISSUES));
        const visibleRows = ROWS.filter((r) => !rowState(r, s).hidden).length;
        return (
          <>
            <div className="clean-meter" aria-label={`Švarumas ${clean} %`}>
              <span className="helper">Švarumas</span>
              <span className="clean-bar"><span style={{ width: `${clean}%` }} /></span>
              <strong>{clean} %</strong>
            </div>
            <span className="helper">Liko problemų: <strong>{left}</strong> · eilučių: <strong>{visibleRows}</strong></span>
          </>
        );
      }}
      footer={
        <div className="clean-legend">
          <span><i className="c-bad" />problema</span>
          <span><i className="c-fix" />ką tik pataisyta</span>
          <span><i className="c-new" />naujas stulpelis</span>
          <span><i className="c-muted" />trūksta reikšmės</span>
        </div>
      }>
      {(s) => (s === S.CSV ? <CsvView /> : <TableView s={s} />)}
    </StepShell>
  );
}
