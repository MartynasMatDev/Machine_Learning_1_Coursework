import type { Lang } from "./i18n";

type L = Record<Lang, string>;

export interface ModelText {
  name: L;
  short: L;
  kind: L;
  icon: string;
  tagline: L;
  steps: { title: L; body: L; icon: string }[];
  strengths: L[];
  weaknesses: L[];
  parts: number;
  photos: "yes" | "no" | "partly";
}

export const MODEL_TEXT: Record<string, ModelText> = {
  nn_main: {
    name: { lt: "Daugiamodalis neuroninis tinklas", en: "Multimodal neural network" },
    short: { lt: "NN su nuotraukomis", en: "NN with photos" },
    kind: { lt: "Neuroninis tinklas", en: "Neural network" },
    icon: "neurology",
    tagline: {
      lt: "Vienas PyTorch tinklas: lentelė, aprašymas ir iki 16 nuotraukų su dėmesio mechanizmu.",
      en: "One PyTorch network: tabular data, description and up to 16 photos with attention.",
    },
    steps: [
      {
        icon: "table_chart",
        title: { lt: "Lentelės požymiai", en: "Tabular features" },
        body: {
          lt: "Plotai, kambariai, tipas, 145 „features“ žymos, vietovės kainų statistikos (be nutekėjimo), geografija ir 32 aprašymo TF-IDF SVD komponentės.",
          en: "Areas, rooms, type, 145 feature tags, leakage-free location price statistics, geography and 32 TF-IDF SVD components of the description.",
        },
      },
      {
        icon: "photo_library",
        title: { lt: "Nuotraukų supratimas", en: "Understanding photos" },
        body: {
          lt: "CLIP ViT-B/32 atpažįsta objektus (baseinas, jūros vaizdas, marmurinė vonia …), kambarių tipus ir jų kokybę; savas K-means išskiria spalvų paletę.",
          en: "CLIP ViT-B/32 recognises objects (pool, sea view, marble bathroom …), room types and their quality; a custom K-means extracts the colour palette.",
        },
      },
      {
        icon: "center_focus_strong",
        title: { lt: "Dėmesys nuotraukoms", en: "Attention over photos" },
        body: {
          lt: "Gated attention MIL sluoksnis pats išmoksta, kurios iš 16 nuotraukų svarbiausios kainai, ir sujungia jas į vieną vektorių.",
          en: "A gated-attention MIL layer learns which of the 16 photos matter most for price and pools them into one vector.",
        },
      },
      {
        icon: "functions",
        title: { lt: "Mokymas tiesiogiai MAPE", en: "Trained on MAPE directly" },
        body: {
          lt: "Nuostoliai = mean(|exp(ŷ − y) − 1|), AdamW + OneCycle, early stopping; galutinė prognozė — 3 seed'ų vidurkis.",
          en: "Loss = mean(|exp(ŷ − y) − 1|), AdamW + OneCycle, early stopping; final prediction averages 3 seeds.",
        },
      },
    ],
    strengths: [
      { lt: "Vienas modelis — lengva išsaugoti ir paleisti", en: "Single model — easy to ship and serve" },
      { lt: "Pats išmoksta, kurios nuotraukos svarbios", en: "Learns which photos matter by itself" },
      { lt: "Optimizuoja tą pačią metriką, kuria vertinamas", en: "Optimises the metric it is judged on" },
    ],
    weaknesses: [
      { lt: "~1,3 p. p. mažiau tikslus nei v3 ansamblis", en: "~1.3 pp less accurate than the v3 ensemble" },
      { lt: "Sklypai ir komercinės patalpos lieka sunkūs", en: "Plots and commercial listings stay hard" },
    ],
    parts: 1,
    photos: "yes",
  },
  nn_be_nuotrauku: {
    name: { lt: "Neuroninis tinklas be nuotraukų", en: "Neural network without photos" },
    short: { lt: "NN be nuotraukų", en: "NN without photos" },
    kind: { lt: "Neuroninis tinklas", en: "Neural network" },
    icon: "hide_image",
    tagline: {
      lt: "Ta pati architektūra be nuotraukų šakos ir be nuotraukų požymių — parodo, ką duoda nuotraukos.",
      en: "Same architecture without the photo branch or photo features — shows what photos contribute.",
    },
    steps: [
      {
        icon: "table_chart",
        title: { lt: "Tik lentelė ir tekstas", en: "Tabular and text only" },
        body: {
          lt: "Tie patys plotai, vieta, žymos ir aprašymo požymiai kaip pagrindiniame modelyje.",
          en: "The same areas, location, tags and description features as the main model.",
        },
      },
      {
        icon: "account_tree",
        title: { lt: "MLP su embedding'ais", en: "MLP with embeddings" },
        body: {
          lt: "Kategorijos (vietovė, tipas, savivaldybė) → embedding'ai; MLP 512 → 256 → 128 → log(kaina).",
          en: "Categories (location, type, municipality) → embeddings; MLP 512 → 256 → 128 → log(price).",
        },
      },
      {
        icon: "compare_arrows",
        title: { lt: "Abliacija", en: "Ablation" },
        body: {
          lt: "Skirtumas su pagrindiniu modeliu = nuotraukų indėlis: −1,3 p. p. test MAPE, labiausiai butams.",
          en: "The gap to the main model is the photos' contribution: −1.3 pp test MAPE, most for apartments.",
        },
      },
    ],
    strengths: [
      { lt: "Greitas, nereikia CLIP modelio", en: "Fast, no CLIP model needed" },
    ],
    weaknesses: [
      { lt: "Nemato būklės, vaizdo ir interjero kokybės", en: "Blind to condition, view and interior quality" },
    ],
    parts: 1,
    photos: "no",
  },
  v3_ensemble: {
    name: { lt: "v3 medžių ir tinklų ansamblis", en: "v3 tree + network ensemble" },
    short: { lt: "v3 ansamblis", en: "v3 ensemble" },
    kind: { lt: "Ansamblis", en: "Ensemble" },
    icon: "hub",
    tagline: {
      lt: "10 modelių (LightGBM, CatBoost, XGBoost, KNN ir 4 neuroniniai tinklai) svertinis vidurkis su segmentų daugikliais.",
      en: "Weighted average of 10 models (LightGBM, CatBoost, XGBoost, KNN and 4 neural networks) with segment multipliers.",
    },
    steps: [
      {
        icon: "science",
        title: { lt: "29 CV eksperimentai", en: "29 CV experiments" },
        body: {
          lt: "Abliacija: kiekviena požymių grupė (vieta, tekstas, geografija, CLIP …) tikrinama atskirai su LightGBM.",
          en: "Ablation: every feature group (location, text, geography, CLIP …) is tested separately with LightGBM.",
        },
      },
      {
        icon: "forest",
        title: { lt: "Medžiai + tinklai", en: "Trees + networks" },
        body: {
          lt: "LightGBM (3 seed'ai, Optuna), CatBoost, XGBoost, KNN ir keturi PyTorch tinklai (MLP, Huber, su nuotraukomis, multi-task).",
          en: "LightGBM (3 seeds, Optuna), CatBoost, XGBoost, KNN and four PyTorch networks (MLP, Huber, photo, multi-task).",
        },
      },
      {
        icon: "balance",
        title: { lt: "Svoriai ir daugikliai", en: "Weights and multipliers" },
        body: {
          lt: "Svoriai optimizuojami OOF prognozėms; kiekvienam segmentui (butai, namai, sklypai, kita) — atskiras daugiklis.",
          en: "Weights are optimised on OOF predictions; each segment (apartments, houses, plots, other) gets its own multiplier.",
        },
      },
    ],
    strengths: [
      { lt: "Tiksliausias: test MAPE 22,81 %", en: "Most accurate: test MAPE 22.81 %" },
      { lt: "Skirtingi modeliai taiso vienas kito klaidas", en: "Diverse models correct each other" },
    ],
    weaknesses: [
      { lt: "10 modelių, 236 MB svorių — sunku palaikyti", en: "10 models, 236 MB of weights — hard to maintain" },
      { lt: "Sunkiau paaiškinti prognozę", en: "Harder to explain a prediction" },
    ],
    parts: 10,
    photos: "partly",
  },
  v2_ensemble: {
    name: { lt: "v2 tekstas, geografija, Optuna", en: "v2 text, geography, Optuna" },
    short: { lt: "v2 ansamblis", en: "v2 ensemble" },
    kind: { lt: "Ansamblis", en: "Ensemble" },
    icon: "travel_explore",
    tagline: {
      lt: "Medžių modelių ansamblis su TF-IDF, geografija, 16 nuotraukų CLIP požymiais ir Optuna derinimu.",
      en: "Tree-model ensemble with TF-IDF, geography, 16-photo CLIP features and Optuna tuning.",
    },
    steps: [
      {
        icon: "article",
        title: { lt: "Tekstas", en: "Text" },
        body: {
          lt: "16 naujų regex žymių, skaičiai iš aprašymų ir TF-IDF → Ridge OOF + 32 SVD komponentės (−1,2 p. p.).",
          en: "16 new regex flags, numbers parsed from descriptions and TF-IDF → Ridge OOF + 32 SVD components (−1.2 pp).",
        },
      },
      {
        icon: "map",
        title: { lt: "Geografija", en: "Geography" },
        body: {
          lt: "Vietovė → savivaldybė (GeoNames), koordinatės, atstumai iki Marbeljos, Malagos ir pakrantės.",
          en: "Location → municipality (GeoNames), coordinates, distances to Marbella, Málaga and the coast.",
        },
      },
      {
        icon: "tune",
        title: { lt: "Optuna ir segmentai", en: "Optuna and segments" },
        body: {
          lt: "30 Optuna bandymų, kvantiliniai nuostoliai, triukšmo valymas; segmentų daugikliai.",
          en: "30 Optuna trials, quantile loss, noise cleaning; per-segment multipliers.",
        },
      },
    ],
    strengths: [{ lt: "Didelis šuolis nuo v1: −2,2 p. p.", en: "Big jump from v1: −2.2 pp" }],
    weaknesses: [{ lt: "Neturi neuroninių tinklų", en: "No neural networks" }],
    parts: 5,
    photos: "partly",
  },
  v1_ensemble: {
    name: { lt: "v1 bazinis ansamblis", en: "v1 baseline ensemble" },
    short: { lt: "v1 ansamblis", en: "v1 ensemble" },
    kind: { lt: "Ansamblis", en: "Ensemble" },
    icon: "foundation",
    tagline: {
      lt: "LightGBM, CatBoost ir KNN ansamblis su vietovės kodavimu, žymomis ir 8 nuotraukų CLIP požymiais.",
      en: "LightGBM, CatBoost and KNN ensemble with location encoding, tags and 8-photo CLIP features.",
    },
    steps: [
      {
        icon: "cleaning_services",
        title: { lt: "Valymas", en: "Cleaning" },
        body: {
          lt: "Stulpelių poslinkio pataisa (1 711 objektų), dublikatų grupės, 15 % test rinkinys.",
          en: "Column-shift fix (1,711 listings), duplicate groups, 15 % test split.",
        },
      },
      {
        icon: "stacked_bar_chart",
        title: { lt: "Požymiai", en: "Features" },
        body: {
          lt: "145 žymos, vietovės target encoding, 11 regex žymių, KNN palyginami objektai, K-means spalvos, CLIP 22 užklausos.",
          en: "145 tags, location target encoding, 11 regex flags, KNN comparables, K-means colours, 22 CLIP prompts.",
        },
      },
      {
        icon: "merge",
        title: { lt: "Ansamblis", en: "Ensemble" },
        body: {
          lt: "LightGBM 0,55 + CatBoost 0,44 + KNN 0,01 ir bendras daugiklis ×0,90.",
          en: "LightGBM 0.55 + CatBoost 0.44 + KNN 0.01 and a global ×0.90 multiplier.",
        },
      },
    ],
    strengths: [{ lt: "Paprastas ir greitas", en: "Simple and fast" }],
    weaknesses: [{ lt: "Nėra teksto modelio ir geografijos", en: "No text model or geography" }],
    parts: 3,
    photos: "partly",
  },
  baseline_rf: {
    name: { lt: "Kitos grupės Random Forest", en: "Other team's Random Forest" },
    short: { lt: "RF (palyginimui)", en: "RF (reference)" },
    kind: { lt: "Atskaitos taškas", en: "Reference" },
    icon: "park",
    tagline: {
      lt: "Random Forest su ~5 nuotraukų požymiais kaip daugikliu — atskaitos taškas palyginimui.",
      en: "Random Forest with ~5 photo features as a multiplier — a reference point.",
    },
    steps: [
      {
        icon: "park",
        title: { lt: "Random Forest", en: "Random Forest" },
        body: {
          lt: "Lentelės požymiai, prognozė padauginama iš kelių nuotraukų požymių. Rezultatas apytikslis (~30 %).",
          en: "Tabular features, prediction scaled by a few photo features. Result is approximate (~30 %).",
        },
      },
    ],
    strengths: [{ lt: "Paprasčiausias", en: "Simplest" }],
    weaknesses: [{ lt: "Didžiausia paklaida", en: "Largest error" }],
    parts: 1,
    photos: "partly",
  },
};

export const GROUP_NAMES: Record<string, L> = {
  size: { lt: "Plotai, kambariai, tipas", en: "Areas, rooms, type" },
  location: { lt: "Vieta", en: "Location" },
  tags: { lt: "„features“ žymos", en: "Feature tags" },
  image_attention: { lt: "Nuotraukų dėmesio šaka", en: "Photo attention branch" },
  description: { lt: "Aprašymas", en: "Description" },
  image_objects: { lt: "Nuotraukų objektai / kambariai", en: "Photo objects / rooms" },
  colors: { lt: "Spalvų paletė", en: "Colour palette" },
};

const IMG_LABELS: Record<string, L> = {
  pool: { lt: "baseinas", en: "pool" },
  sea_view: { lt: "jūros vaizdas", en: "sea view" },
  garden: { lt: "sodas", en: "garden" },
  modern_kitchen: { lt: "moderni virtuvė", en: "modern kitchen" },
  old_kitchen: { lt: "sena virtuvė", en: "old kitchen" },
  luxury_living: { lt: "prabangi svetainė", en: "luxury living room" },
  old_interior: { lt: "senas interjeras", en: "dated interior" },
  luxury_villa: { lt: "prabangi vila", en: "luxury villa" },
  apartment_block: { lt: "daugiabutis", en: "apartment block" },
  country_house: { lt: "kaimo namas", en: "country house" },
  marble_bath: { lt: "marmurinė vonia", en: "marble bathroom" },
  small_room: { lt: "mažas kambarys", en: "small room" },
  empty_room: { lt: "tuščias kambarys", en: "empty room" },
  plot_land: { lt: "sklypas", en: "plot of land" },
  golf: { lt: "golfo laukas", en: "golf course" },
  mountain_view: { lt: "kalnų vaizdas", en: "mountain view" },
  terrace: { lt: "terasa", en: "terrace" },
  bedroom: { lt: "miegamasis", en: "bedroom" },
  kitchen: { lt: "virtuvė", en: "kitchen" },
  bathroom: { lt: "vonia", en: "bathroom" },
  exterior: { lt: "fasadas", en: "exterior" },
  living: { lt: "svetainė", en: "living room" },
  floor_plan: { lt: "planas", en: "floor plan" },
  aerial: { lt: "vaizdas iš oro", en: "aerial view" },
  street: { lt: "gatvė", en: "street" },
  pool_area: { lt: "baseino zona", en: "pool area" },
  beach: { lt: "paplūdimys", en: "beach" },
  dining: { lt: "valgomasis", en: "dining room" },
  quality_index: { lt: "kokybės indeksas", en: "quality index" },
  quality_top3: { lt: "kokybė (top 3)", en: "quality (top 3)" },
};

/** clip_sea_view_max → „jūros vaizdas (max)“ */
export function imageFeatureLabel(key: string, lang: Lang): string {
  let m = key.match(/^clip_(.+)_(max|mean)$/);
  if (m) {
    const base = IMG_LABELS[m[1]]?.[lang] ?? m[1].replaceAll("_", " ");
    return `${base} (${m[2] === "max" ? "max" : lang === "lt" ? "vid." : "avg"})`;
  }
  m = key.match(/^room_frac_(.+)$/);
  if (m) return `${IMG_LABELS[m[1]]?.[lang] ?? m[1]} — ${lang === "lt" ? "nuotraukų dalis" : "photo share"}`;
  m = key.match(/^room_q_(.+)$/);
  if (m) return `${IMG_LABELS[m[1]]?.[lang] ?? m[1]} — ${lang === "lt" ? "kokybė" : "quality"}`;
  m = key.match(/^room_(quality_.+)$/);
  if (m) return IMG_LABELS[m[1]]?.[lang] ?? m[1];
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

// Ansamblių narių aprašai (pagal experiments/v1–v3 README).
export const MEMBER_TEXT: Record<string, { kind: L; body: L }> = {
  lgb_seeds: { kind: { lt: "LightGBM", en: "LightGBM" }, body: {
    lt: "Gradientinio stiprinimo sprendimų medžiai (LightGBM) su visais požymiais ir Optuna parinktais parametrais. Apmokomas 3 kartus su skirtingais seed'ais ir prognozės suvidurkinamos — taip sumažėja atsitiktinumas. Stipriausias medžių modelis.",
    en: "Gradient-boosted decision trees (LightGBM) with all features and Optuna-tuned parameters. Trained 3 times with different seeds and the predictions averaged, which reduces randomness. The strongest tree model." } },
  lgb_q: { kind: { lt: "LightGBM, kvantilinis", en: "LightGBM, quantile" }, body: {
    lt: "Tas pats LightGBM, bet mokomas kvantiline nuostolių funkcija (α = 0,45): prognozuoja šiek tiek žemiau medianos, nes MAPE labiau baudžia per dideles prognozes.",
    en: "The same LightGBM trained with a quantile loss (α = 0.45): it predicts slightly below the median because MAPE punishes over-predictions more." } },
  lgb_full: { kind: { lt: "LightGBM", en: "LightGBM" }, body: {
    lt: "LightGBM su visomis v1 požymių grupėmis: plotai, žymos, vietos kodavimas, regex iš aprašymų, KNN palyginami objektai, spalvos ir CLIP nuotraukų požymiai.",
    en: "LightGBM with all v1 feature groups: areas, tags, location encoding, description regex, KNN comparables, colours and CLIP photo features." } },
  cat_sel: { kind: { lt: "CatBoost", en: "CatBoost" }, body: {
    lt: "CatBoost sprendimų medžiai su atrinktais požymiais (be KNN ir spalvų, kurie nepadėjo). CatBoost pats gerai tvarko kategorijas (vietovė, tipas), todėl klaidos kitokios nei LightGBM.",
    en: "CatBoost decision trees on the selected features (without KNN and colours, which did not help). CatBoost handles categories (location, type) natively, so its errors differ from LightGBM's." } },
  cat_full: { kind: { lt: "CatBoost", en: "CatBoost" }, body: {
    lt: "CatBoost su visomis požymių grupėmis. Panašus į cat_sel, bet mato daugiau (ir triukšmingesnių) požymių — ansambliui suteikia įvairovės.",
    en: "CatBoost with all feature groups. Similar to cat_sel but sees more (and noisier) features — adds diversity to the ensemble." } },
  cat_q: { kind: { lt: "CatBoost, kvantilinis", en: "CatBoost, quantile" }, body: {
    lt: "CatBoost su kvantiline nuostolių funkcija (α = 0,45).",
    en: "CatBoost with a quantile loss (α = 0.45)." } },
  xgb_full: { kind: { lt: "XGBoost", en: "XGBoost" }, body: {
    lt: "Dar viena gradientinio stiprinimo medžių biblioteka (XGBoost) su visais požymiais. Atskirai silpnesnis, bet klaidos šiek tiek kitokios.",
    en: "Another gradient-boosted tree library (XGBoost) with all features. Weaker alone, but its errors differ slightly." } },
  knn_reg: { kind: { lt: "KNN regresija", en: "KNN regression" }, body: {
    lt: "Savas k artimiausių kaimynų įgyvendinimas: kaina = panašiausių objektų (pagal plotą, vietą, žymas, nuotraukas) kainų vidurkis. Paprastas, atskirai silpnas, todėl svoris mažas.",
    en: "A custom k-nearest-neighbours implementation: price = mean price of the most similar listings (by area, location, tags, photos). Simple and weak alone, hence a small weight." } },
  nn_mlp: { kind: { lt: "Neuroninis tinklas", en: "Neural network" }, body: {
    lt: "PyTorch MLP: lentelės požymiai + kategorijų embedding'ai → 512 → 256 → 128 neuronų, mokomas tiesiogiai MAPE nuostoliais.",
    en: "PyTorch MLP: tabular features + category embeddings → 512 → 256 → 128 neurons, trained directly on MAPE loss." } },
  nn_huber: { kind: { lt: "Neuroninis tinklas", en: "Neural network" }, body: {
    lt: "Toks pat MLP kaip nn_mlp, bet su Huber nuostoliais log skalėje — mažiau jautrus išskirtims, todėl klaidos kitokios.",
    en: "The same MLP as nn_mlp but with a Huber loss on the log scale — less sensitive to outliers, so its errors differ." } },
  nn_img: { kind: { lt: "Neuroninis tinklas + nuotraukos", en: "Neural network + photos" }, body: {
    lt: "Lentelės šaka + nuotraukų šaka su dėmesio mechanizmu: tinklas pats išmoksta, kurios iš iki 16 nuotraukų svarbiausios kainai. Dabartinio pagrindinio modelio pirmtakas.",
    en: "Tabular branch + photo branch with attention: the network learns which of up to 16 photos matter most for price. The forerunner of the current main model." } },
  nn_multi: { kind: { lt: "Neuroninis tinklas, 3 šakos", en: "Neural network, 3 branches" }, body: {
    lt: "nn_img + trečia šaka per visą TF-IDF aprašymo vektorių (60 000 požymių). Atskirai silpniausias iš tinklų (persimoko), bet ansamblyje naudingas — jo klaidos kitokios.",
    en: "nn_img + a third branch over the full TF-IDF description vector (60,000 features). The weakest network alone (overfits), but useful in the ensemble — its errors differ." } },
};
