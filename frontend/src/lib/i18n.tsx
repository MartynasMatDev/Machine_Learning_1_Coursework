import { createContext, useContext, useMemo, type ReactNode } from "react";

/** Puslapis tik lietuvių kalba. `Lang` paliktas tekstų objektams ({ lt: "…" }). */
export type Lang = "lt";
type Dict = Record<string, string>;

const lt: Dict = {
  "app.title": "NT kainų prognozė",
  "app.subtitle": "Costa del Sol",
  "nav.models": "Modeliai",
  "nav.data": "Duomenys",
  "nav.features": "Požymiai",
  "nav.predict": "Prognozė",
  "nav.compare": "Palyginimas",

  "common.loading": "Įkeliama…",
  "common.retry": "Bandyti dar kartą",
  "common.error": "Nepavyko gauti duomenų",
  "common.network": "Serveris nepasiekiamas. Ar paleistas docker compose up (arba ./serve.sh)?",
  "common.live": "Veikia gyvai",
  "common.archived": "Tik rezultatai",
  "common.rank": "Vieta",
  "common.best": "Tiksliausias",
  "common.main": "Pagrindinis",
  "common.lower_better": "mažiau — geriau",
  "common.test_set": "test rinkinys, 1 799 objektai",
  "common.pp": "p. p.",
  "common.bedrooms": "Miegamieji",
  "common.bathrooms": "Vonios",
  "common.indoor": "Pastato plotas",
  "common.outdoor": "Sklypas / terasa",

  "metric.MAPE": "Test MAPE",
  "metric.MAPE.hint": "vidutinė absoliuti procentinė paklaida",
  "metric.MdAPE": "Test MdAPE",
  "metric.MdAPE.hint": "medianinė procentinė paklaida",
  "metric.R2_log": "R² (log)",
  "metric.R2_log.hint": "paaiškinta log-kainos dispersija",
  "metric.CV": "CV MAPE",
  "metric.CV.hint": "5-fold kryžminė validacija",
  "metric.within20": "±20 % tikslumu",
  "metric.within20.hint": "prognozių dalis",
  "metric.within10": "±10 % tikslumu",

  "seg.butai": "Butai",
  "seg.namai": "Namai",
  "seg.sklypai": "Sklypai",
  "seg.kita": "Komercinės / kita",

  "home.eyebrow": "Mašininio mokymo projektas · 12 022 objektai · 212 tūkst. nuotraukų",
  "home.title": "Modeliai",

  "model.how": "Kaip veikia",
  "model.anim": "Kaip tai atrodo",
  "model.segments": "Paklaida pagal segmentą",
  "model.segments.sub": "Test MAPE, %",
  "model.scatter": "Prognozė ir tikra kaina",
  "model.scatter.sub": "Kiekvienas taškas — test objektas; įstrižainė — tobula prognozė",
  "model.hist": "Paklaidų pasiskirstymas",
  "model.hist.sub": "(prognozė − tikra) / tikra, %",
  "model.deciles": "Paklaida pagal kainos lygį",
  "model.deciles.sub": "Test MAPE kiekviename kainos dešimtadalyje",
  "model.groups": "Kas svarbiausia tinklui",
  "model.groups.sub": "Permutacinė svarba: kiek padidėja MAPE sumaišius požymių grupę (p. p.)",
  "model.imgfeat": "Nuotraukų požymiai, lemiantys kainą",
  "model.imgfeat.sub": "MAPE padidėjimas sumaišius vieną požymį (p. p.)",
  "model.params": "parametrų",
  "model.seeds": "seed'ų vidurkis",
  "model.try": "Išbandyti modelį",
  "model.vs_other": "Palyginti su kitu tinklu",
  "model.vs_main": "Palyginti su pagrindiniu",
  "model.photos": "Ką duoda nuotraukos",
  "model.photos.sub": "NN su nuotraukomis ir NN be nuotraukų tame pačiame test rinkinyje (gyvai)",
  "model.photos.with": "Su nuotraukomis",
  "model.photos.without": "Be nuotraukų",
  "model.photos.share": "objektų prognozė pagerėja dėl nuotraukų",
  "model.not_live": "Šio modelio svorių nėra models/nn_be_nuotrauku/ — rodomi išsaugoti rezultatai. Apmokyti: docker compose --profile models up --build",

  "data.title": "Kaip buvo apdoroti duomenys",
  "data.lead":
    "Real Estate Southern Spain 2024 rinkinys (Zenodo): CSV lentelė, anglų kalbos aprašymai ir nuotraukos. Prieš mokymą duomenys išvalyti, pataisytos rinkinio klaidos ir padalinti taip, kad test rinkinys niekur nenutekėtų į mokymą.",
  "data.flow": "Nuo neapdoroto CSV iki mokymo",
  "data.split": "Duomenų padalijimas",
  "data.split.sub": "Objektų skaičius; dublikatų grupės visada vienoje dalyje",
  "data.images": "Nuotraukų apdorojimas",
  "data.leak": "Apsauga nuo nutekėjimo",

  "feat.title": "Kiek požymių ir iš kur jie gauti",
  "feat.lead":
    "Kiekvienas objektas paverčiamas skaičių vektoriumi. NN su nuotraukomis gauna {with} požymių ({withNum} skaitinių + {cat} kategoriniai) ir iki 16 nuotraukų vektorių; NN be nuotraukų — {without} požymių ({withoutNum} skaitinių + {cat} kategoriniai).",
  "feat.chart": "Požymių skaičius pagal grupę",
  "feat.chart.sub": "Mėlyna — lentelė ir tekstas (abu tinklai), violetinė — nuotraukos (tik NN su nuotraukomis)",
  "feat.table": "Visos požymių grupės",
  "feat.col.group": "Grupė",
  "feat.col.n": "Kiekis",
  "feat.col.how": "Kaip gauta",
  "feat.col.src": "Šaltinis",
  "feat.col.used": "Naudoja",
  "feat.prep": "Prieš paduodant į tinklą",

  "cmp.title": "Modelių palyginimas",
  "cmp.board": "Kuris modelis tikslesnis?",
  "cmp.board.sub": "Test MAPE tame pačiame atidėtame rinkinyje (1 799 objektai, modeliai jų nematė)",
  "cmp.verdict": "Išvada",
  "cmp.verdict.body":
    "Nuotraukos sumažina paklaidą {gap} p. p. ({with} vietoj {without}); {share} test objektų prognozė su nuotraukomis tikslesnė. Abu tinklai gerokai tikslesni už kitos grupės Random Forest (~{rf}), kuris čia pateiktas tik kaip atskaitos taškas.",
  "cmp.table": "Rodiklių lentelė",
  "cmp.col.model": "Modelis",
  "cmp.col.kind": "Tipas",
  "cmp.col.features": "Požymiai",
  "cmp.photos": "Mato nuotraukas",
  "cmp.seg": "Paklaida pagal segmentą",
  "cmp.seg.sub": "Test MAPE, % — NN su nuotraukomis ir be jų",
  "cmp.ladder": "Nuo atskaitos iki pagrindinio modelio",
  "cmp.ladder.sub": "Test MAPE, % · * apytiksliai — kitos grupės rezultatas",
  "cmp.yes": "Taip",
  "cmp.no": "Ne",
  "cmp.partly": "Iš dalies",
  "cmp.approx": "apytiksliai — kitos grupės rezultatas",

  "pr.title": "Kainos prognozė",
  "pr.model": "Modelis",
  "pr.model.fallback": "šio modelio svorių nėra (models/nn_be_nuotrauku/), todėl skaičiuojama modeliu „{main}“",
  "pr.location": "Vietovė",
  "pr.kind": "Objekto tipas",
  "pr.tags": "Žymos",
  "pr.tags.search": "Ieškoti žymų",
  "pr.desc": "Aprašymas (anglų kalba)",
  "pr.photos": "Nuotraukos",
  "pr.photos.hint": "JPG / PNG / WebP, iki {n} vnt.",
  "pr.photos.add": "Pridėti nuotraukų",
  "pr.photos.off": "Nuotraukų modelis neįdiegtas (python models/download_data.py --clip) — prognozė be nuotraukų.",
  "pr.photos.unused": "NN be nuotraukų nuotraukų nenaudoja — pasirinkite „NN su nuotraukomis“, kad jos būtų įvertintos.",
  "pr.submit": "Prognozuoti",
  "pr.example": "Užpildyti pavyzdžiu",
  "pr.clear": "Išvalyti",
  "pr.result": "Prognozuojama kaina",
  "pr.range": "Tikėtinas intervalas (± test MAPE)",
  "pr.type": "Atpažintas tipas",
  "pr.tags_effect": "Žymų įtaka kainai",
  "pr.tags_effect.sub": "Kiek pasikeistų prognozė, jei žymos nebūtų",
  "pr.area": "Kaina pagal pastato plotą",
  "pr.area.sub": "Ta pati prognozė keičiant tik plotą",
  "pr.imgfeat": "Nuotraukose atpažinta",
  "pr.empty": "Užpildykite formą ir paspauskite „Prognozuoti“.",
  "pr.required": "Vietovė ir tipas privalomi",
  "pr.used_images": "Panaudota nuotraukų: {n}",
  "pr.no_tags": "Pridėkite žymų, kad pamatytumėte jų įtaką.",

  "foot.data": "Duomenys: Real Estate Southern Spain 2024 (Zenodo, CC BY-NC-SA 4.0).",
  "foot.api": "API dokumentacija",
};

interface I18n {
  lang: Lang;
  t: (key: string, vars?: Record<string, string | number>) => string;
  num: (v: number | null | undefined, digits?: number) => string;
  pct: (v: number | null | undefined, digits?: number) => string;
  eur: (v: number | null | undefined, compact?: boolean) => string;
}

const Ctx = createContext<I18n | null>(null);

export function I18nProvider({ children }: { children: ReactNode }) {
  const value = useMemo<I18n>(() => {
    const locale = "lt-LT";
    const nf = (d: number) => new Intl.NumberFormat(locale, { minimumFractionDigits: d, maximumFractionDigits: d });
    const eurFull = new Intl.NumberFormat(locale, { style: "currency", currency: "EUR", maximumFractionDigits: 0 });
    const eurCompact = new Intl.NumberFormat(locale, { style: "currency", currency: "EUR", notation: "compact", maximumFractionDigits: 1 });
    return {
      lang: "lt",
      t: (key, vars) => {
        let s = lt[key] ?? key;
        if (vars) for (const [k, v] of Object.entries(vars)) s = s.replaceAll(`{${k}}`, String(v));
        return s;
      },
      num: (v, d = 0) => (v == null || Number.isNaN(v) ? "—" : nf(d).format(v)),
      pct: (v, d = 2) => (v == null || Number.isNaN(v) ? "—" : `${nf(d).format(v)} %`),
      eur: (v, compact) => (v == null || Number.isNaN(v) ? "—" : (compact ? eurCompact : eurFull).format(v)),
    };
  }, []);
  return <Ctx.Provider value={value}>{children}</Ctx.Provider>;
}

export function useI18n() {
  const c = useContext(Ctx);
  if (!c) throw new Error("I18nProvider missing");
  return c;
}
