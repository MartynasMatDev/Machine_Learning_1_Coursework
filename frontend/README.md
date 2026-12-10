# Frontend (React + Vite + TypeScript, IBM Carbon Design System)

Vienas ilgas puslapis modeliams rodyti, palyginti ir išbandyti. UI — [IBM Carbon](https://carbondesignsystem.com/)
(`@carbon/react`, **White** tema), grafikai — Carbon Charts (`@carbon/charts-react`), piktogramos —
`@carbon/icons-react`, šriftas — IBM Plex (talpinamas lokaliai, be CDN). Kalbos: lietuvių ir anglų.

## Paleidimas

```bash
./serve.sh      # iš projekto šaknies: Python aplinka + frontend build + FastAPI → http://127.0.0.1:8000
./dev.sh        # kūrimas: FastAPI --reload (:8000) + Vite su karštu perkrovimu → http://localhost:5173
```

Tik frontend: `cd frontend && npm ci && npm run dev` (API tikimasi `http://127.0.0.1:8000`, keičiama `NT_API_URL`).
`npm run build` → `frontend/dist/` (jį pateikia FastAPI), `npm run typecheck` — TypeScript patikra.

## Puslapio sekcijos

Viršuje — Carbon UI shell antraštė; paspaudus nuorodą puslapis sklandžiai nuslenka į sekciją, aktyvi sekcija
paryškinama slenkant (scroll-spy), adresas atnaujinamas (`/#prognoze` atsidaro iškart toje vietoje).
Mobiliame — šoninis meniu.

| Sekcija | Turinys |
|---|---|
| `#modeliai` | Pirmoji sekcija. Didelės modelių pasirinkimo plytelės: **pagrindinis NN per vidurį**, aplink — v1, v2, v3, NN be nuotraukų. Pasirinkto modelio aprašas: kaip veikia (žingsniai) ir **interaktyvi animacija** — neuroninio tinklo schema su tekančiu signalu ir nuotraukų dėmesio svoriais (spustelėjus nuotrauką ji išjungiama, svoriai persiskirsto) arba ansamblio narių svertinis vidurkis (narius galima išjungti); rodikliai, paklaida pagal segmentą. Pagrindiniam modeliui — gyva test rinkinio statistika (prognozė vs tikra kaina, paklaidų pasiskirstymas, paklaida pagal kainos lygį, požymių svarba, ką duoda nuotraukos); ansambliams — sudėtis, svoriai, segmentų daugikliai, CV eksperimentai |
| `#prognoze` | Prognozė **pasirinktu modeliu** (jei jo svoriai įdėti į `models/<id>/`, kitaip — pagrindiniu, apie tai parašoma): kaina, intervalas, kiekvienos žymos įtaka kainai, kainos kreivė pagal plotą; nuotraukos, jei įdiegtas CLIP ONNX |
| `#palyginimas` | Reitingas pagal test MAPE ir verdiktas, kuris modelis geresnis; lentelė, segmentai, versijų istorija |

Gyvai veikia tik pagrindinis modelis (`models/main/`); ankstesnių versijų svoriai į repozitoriją nedėti,
todėl jų aprašuose rodomi išsaugoti rezultatai (`experiments/*/ensemble.json`, `results.csv`).

## Struktūra

```
src/
├── main.tsx, App.tsx          # įėjimas; antraštė su navigacija, scroll-spy, sekcijos
├── styles.scss                # Carbon (tik naudojami komponentai, White tema) + puslapio išdėstymas
├── lib/
│   ├── api.ts, useApi.ts      # API klientas, tipai, kešuojami hook'ai
│   ├── scroll.ts              # sekcijų sąrašas, sklandus slinkimas
│   ├── i18n.tsx               # LT / EN tekstai, skaičių ir valiutos formatai
│   └── content.ts             # modelių aprašymai (kaip veikia, privalumai / trūkumai)
├── components/                # charts (Carbon Charts), ModelAnimation, ImageHighlights, common, icons
└── sections/                  # Models, Predict, Compare
```

required stuff for ai
