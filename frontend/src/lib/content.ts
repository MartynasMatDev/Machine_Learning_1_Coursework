import type { Lang } from "./i18n";

type L = Record<Lang, string>;

export interface ModelText {
  name: L;
  short: L;
  kind: L;
  tagline: L;
  steps: { title: L; body: L }[];
  /** įvesties požymių skaičius (skaitiniai + kategoriniai), žr. FEATURE_GROUPS */
  features: string;
  photos: "yes" | "no" | "partly";
}

export const MODEL_TEXT: Record<string, ModelText> = {
  nn_main: {
    name: { lt: "Neuroninis tinklas su nuotraukomis" },
    short: { lt: "NN su nuotraukomis" },
    kind: { lt: "Pagrindinis modelis · daugiamodalis tinklas" },
    tagline: { lt: "Lentelė, aprašymas ir iki 16 nuotraukų: tinklas dėmesio mechanizmu pats parenka, kurios nuotraukos svarbiausios kainai." },
    steps: [
      { title: { lt: "Lentelės ir teksto požymiai" },
        body: { lt: "Plotai, kambariai, tipas, 145 „features“ žymos, vietovės kainų statistikos (be nutekėjimo), geografija, 35 iš aprašymo ištraukti požymiai ir 32 TF-IDF SVD komponentės." } },
      { title: { lt: "Nuotraukų supratimas" },
        body: { lt: "CLIP ViT-B/32 atpažįsta objektus (baseinas, jūros vaizdas, marmurinė vonia …), kambarių tipus ir jų kokybę; savas K-means išskiria spalvų paletę — dar 95 požymiai." } },
      { title: { lt: "Dėmesys nuotraukoms" },
        body: { lt: "Gated attention MIL sluoksnis pats išmoksta, kurios iš iki 16 nuotraukų svarbiausios kainai, ir sujungia jų CLIP vektorius į vieną 128 skaičių vektorių." } },
      { title: { lt: "Mokymas tiesiogiai MAPE" },
        body: { lt: "Nuostoliai = mean(|exp(ŷ − y) − 1|), AdamW + OneCycle, early stopping pagal vidinį 10 % pjūvį; galutinė prognozė — 3 seed'ų vidurkis." } },
    ],
    features: "356 + 16 × 512",
    photos: "yes",
  },
  nn_be_nuotrauku: {
    name: { lt: "Neuroninis tinklas be nuotraukų" },
    short: { lt: "NN be nuotraukų" },
    kind: { lt: "Palyginimas · tik lentelė ir tekstas" },
    tagline: { lt: "Ta pati architektūra be nuotraukų šakos ir be nuotraukų požymių — parodo, ką kainos prognozei duoda nuotraukos." },
    steps: [
      { title: { lt: "Tik lentelė ir tekstas" },
        body: { lt: "Tie patys 261 požymis kaip pagrindiniame modelyje, tik be 95 nuotraukų požymių ir be nuotraukų vektorių." } },
      { title: { lt: "MLP su embedding'ais" },
        body: { lt: "Kategorijos (vietovė, tipas, savivaldybė) → embedding'ai; skaitiniai požymiai → MLP 512 → 256 → 128 → log(kaina)." } },
      { title: { lt: "Abliacija" },
        body: { lt: "Mokoma tais pačiais hiperparametrais, seed'ais ir fold'ais, todėl skirtumas su pagrindiniu modeliu = nuotraukų indėlis." } },
    ],
    features: "261",
    photos: "no",
  },
  baseline_rf: {
    name: { lt: "Kitos grupės Random Forest" },
    short: { lt: "Random Forest (atskaita)" },
    kind: { lt: "Atskaitos taškas" },
    tagline: { lt: "Random Forest su keliais nuotraukų požymiais kaip daugikliu — rezultatas apytikslis (~30 %), pateiktas tik palyginimui." },
    steps: [],
    features: "~",
    photos: "partly",
  },
};

export const GROUP_NAMES: Record<string, L> = {
  size: { lt: "Plotai, kambariai, tipas" },
  location: { lt: "Vieta" },
  tags: { lt: "„features“ žymos" },
  image_attention: { lt: "Nuotraukų dėmesio šaka" },
  description: { lt: "Aprašymas" },
  image_objects: { lt: "Nuotraukų objektai / kambariai" },
  colors: { lt: "Spalvų paletė" },
};

// ------------------------------------------------------------------ duomenų apdorojimas
export const DATA_SPLIT = [
  { label: "Fold 0", value: 2045 },
  { label: "Fold 1", value: 2045 },
  { label: "Fold 2", value: 2045 },
  { label: "Fold 3", value: 2044 },
  { label: "Fold 4", value: 2044 },
  { label: "Test (15 %)", value: 1799 },
];

export const LEAK_RULES: string[] = [
  "15 % objektų (1 799) atidėti test rinkiniui dar prieš bet kokį mokymą; likę 10 223 suskirstyti į 5 grupinius fold'us savu deterministiniu algoritmu.",
  "Vietovių kainų statistikos (target encoding) skaičiuojamos tik iš mokymo dalies; pačioms mokymo eilutėms — vidiniais 5 fold'ais, kad eilutė nematytų savo kainos.",
  "TF-IDF žodynas, SVD, normalizavimas (QuantileTransformer) ir trūkstamų reikšmių medianos — tik iš mokymo duomenų.",
  "Early stopping — pagal vidinį 10 % mokymo pjūvį, ne pagal test rinkinį.",
];

// ------------------------------------------------------------------ požymiai
export interface FeatureGroup {
  key: string;
  name: string;
  n: number;
  how: string;
  src: string;
  image: boolean;
}

/** Tikslūs skaičiai iš models/main/nn_main.pt („columns“): 351 skaitinis + 5 kategoriniai = 356. */
export const FEATURE_GROUPS: FeatureGroup[] = [
  { key: "tags", name: "„features“ žymos", n: 145, image: false, src: "CSV",
    how: "Multi-hot: 1, jei skelbime yra žyma („Private Pool“, „Sea Views“ …). Paliktos žymos, pasitaikančios ≥ 30 kartų (145 iš 147)." },
  { key: "clip", name: "Nuotraukų objektai (CLIP)", n: 56, image: true, src: "Nuotraukos",
    how: "28 zero-shot užklausos (baseinas, jūros vaizdas, sodas, moderni / sena virtuvė, marmurinė vonia, golfo laukas …) × max ir vidurkis per nuotraukas." },
  { key: "text", name: "Aprašymo požymiai", n: 36, image: false, src: "Aprašymas",
    how: "30 regex žymių (sea view, frontline, renovated, to reform, leasehold, rustic …), 5 skaičiai (pastato / sklypo / terasos plotas, atstumas iki paplūdimio, statybos metai) ir aprašymo ilgis." },
  { key: "svd", name: "Aprašymo TF-IDF → SVD", n: 32, image: false, src: "Aprašymas",
    how: "TF-IDF (1–2 gramos, iki 60 000 žodžių junginių) → TruncatedSVD į 32 komponentes; mokoma tik ant mokymo aprašymų." },
  { key: "rooms", name: "Kambariai, kokybė, nuotraukų sk.", n: 21, image: true, src: "Nuotraukos",
    how: "14 kambarių tipų dalys (fasadas, svetainė, virtuvė, vonia …), 4 kokybės balai (virtuvė, svetainė, vonia, fasadas), kokybės indeksas, top-3 kokybė ir nuotraukų skaičius." },
  { key: "loc", name: "Vietovės kodavimai", n: 19, image: false, src: "CSV + kaina (tik train)",
    how: "Glodintas target encoding: vidutinė log-kaina ir kaina už m² vietovei, regionui, savivaldybei, tipas × regionas, rūšis × savivaldybė; objektų skaičius, kainų kvartiliai ir sklaida." },
  { key: "size", name: "Plotai, kambariai, tipas", n: 18, image: false, src: "CSV",
    how: "Miegamieji, vonios, pastato ir sklypo plotai (ir jų log), santykiai (vonios / miegamajam, m² / miegamajam, sklypas / pastatas), žymų skaičius, žemės ir „be miegamųjų“ žymės." },
  { key: "colors", name: "Spalvų paletė", n: 18, image: true, src: "Nuotraukos",
    how: "Savas K-means (K = 5) kiekvienai nuotraukai → 9 spalvų / šviesumo rodikliai × vidurkis ir max per nuotraukas." },
  { key: "geo", name: "Geografija", n: 6, image: false, src: "GeoNames",
    how: "Vietovė → savivaldybė (reverse_geocoder, be interneto): platuma, ilguma, atstumai iki Marbeljos, Malagos ir pakrantės, ar tai rajonas." },
  { key: "cat", name: "Kategorijos (embedding'ai)", n: 5, image: false, src: "CSV",
    how: "Tipas (11 reikšmių), pavadinimo rūšis (39), vietovė ir jos pirma dalis (po 221), savivaldybė (57) → išmokstami embedding'ų vektoriai." },
];

export const FEATURE_TOTALS = (() => {
  const all = FEATURE_GROUPS.reduce((s, g) => s + g.n, 0);
  const img = FEATURE_GROUPS.filter((g) => g.image).reduce((s, g) => s + g.n, 0);
  const cat = FEATURE_GROUPS.find((g) => g.key === "cat")!.n;
  return { with: all, without: all - img, image: img, cat, withNum: all - cat, withoutNum: all - img - cat };
})();

export const FEATURE_PREP: string[] = [
  "Trūkstamos skaitinės reikšmės → mediana (iš mokymo) + atskira trūkumo žymė (351 → 475 įėjimų).",
  "QuantileTransformer → normalinis skirstinys: plotai ir kainos statistikos tampa palyginamo masto.",
  "Kategorijos → sveikieji indeksai → embedding'ai; nematyta reikšmė → atskiras „nežinoma“ indeksas.",
  "Nuotraukos: iki 16 CLIP vektorių (16 × 512) + kaukė, kurios vietos tuščios — į dėmesio šaką.",
];

// ------------------------------------------------------------------ nuotraukų žymės
const IMG_LABELS: Record<string, string> = {
  pool: "baseinas", sea_view: "jūros vaizdas", garden: "sodas", modern_kitchen: "moderni virtuvė",
  old_kitchen: "sena virtuvė", luxury_living: "prabangi svetainė", old_interior: "senas interjeras",
  luxury_villa: "prabangi vila", apartment_block: "daugiabutis", country_house: "kaimo namas",
  marble_bath: "marmurinė vonia", small_room: "mažas kambarys", empty_room: "tuščias kambarys",
  plot_land: "sklypas", golf: "golfo laukas", mountain_view: "kalnų vaizdas", terrace: "terasa",
  bedroom: "miegamasis", kitchen: "virtuvė", bathroom: "vonia", exterior: "fasadas", living: "svetainė",
  floor_plan: "planas", aerial: "vaizdas iš oro", street: "gatvė", pool_area: "baseino zona", beach: "paplūdimys",
  dining: "valgomasis", quality_index: "kokybės indeksas", quality_top3: "kokybė (top 3)",
};

/** clip_sea_view_max → „jūros vaizdas (max)“ */
export function imageFeatureLabel(key: string, _lang: Lang = "lt"): string {
  let m = key.match(/^clip_(.+)_(max|mean)$/);
  if (m) return `${IMG_LABELS[m[1]] ?? m[1].replaceAll("_", " ")} (${m[2] === "max" ? "max" : "vid."})`;
  m = key.match(/^room_frac_(.+)$/);
  if (m) return `${IMG_LABELS[m[1]] ?? m[1]} — nuotraukų dalis`;
  m = key.match(/^room_q_(.+)$/);
  if (m) return `${IMG_LABELS[m[1]] ?? m[1]} — kokybė`;
  m = key.match(/^room_(quality_.+)$/);
  if (m) return IMG_LABELS[m[1]] ?? m[1];
  return key;
}

export const EXAMPLE_PROPERTY = {
  location: "Nueva Andalucía, Costa del Sol",
  kind: "Apartment",
  bedrooms: 3,
  bathrooms: 2,
  indoor: 135,
  outdoor: 40,
  features: ["Private Terrace", "Communal Pool", "Sea Views", "Air Conditioning Climate Control", "Gated Complex Security"],
  description:
    "Spacious and bright apartment in a gated complex with communal pool and gardens, a large terrace with panoramic sea views, fully fitted modern kitchen, close to Puerto Banus and golf courses.",
};
