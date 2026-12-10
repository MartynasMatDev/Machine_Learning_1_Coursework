# Frontend (React + Vite + TypeScript, IBM Carbon Design System)

Vienas ilgas puslapis modeliams rodyti, palyginti ir išbandyti. UI — [IBM Carbon](https://carbondesignsystem.com/)
(`@carbon/react`, **White** tema), grafikai — Carbon Charts (`@carbon/charts-react`), piktogramos —
`@carbon/icons-react`, šriftas — IBM Plex (talpinamas lokaliai, be CDN). Kalba: lietuvių.

## Paleidimas

```bash
docker compose up --build   # iš projekto šaknies: viskas Docker'yje → http://localhost:8000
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
| `#modeliai` | Du dideli blokai: **NN su nuotraukomis** (pagrindinis) ir **NN be nuotraukų** — test MAPE, MdAPE, R², CV, ±20 %, požymių skaičius, paklaida pagal segmentą, mygtukai „Prognozuoti šiuo modeliu“ ir „Plačiau“. Pasirinkto tinklo aprašas: žingsniai, interaktyvi tinklo animacija, gyva test statistika (segmentai lyginant su kitu tinklu, prognozė vs tikra kaina, paklaidos, dešimtadaliai, požymių svarba) |
| `#duomenys` | Kaip apdoroti duomenys: nuo neapdoroto CSV iki mokymo (poslinkio pataisa, šalinimas, plotai, triukšmas, dublikatai, tikslas), padalijimas train / 5 fold'ai / test, apsauga nuo nutekėjimo, nuotraukų apdorojimas |
| `#pozymiai` | Kiek požymių naudoja kiekvienas tinklas (356 / 261 + nuotraukų vektoriai) ir kaip gauta kiekviena grupė; normalizavimas prieš tinklą |
| `#prognoze` | Prognozė pasirinktu tinklu (perjungiklis NN su / be nuotraukų): kaina, intervalas, žymų įtaka, kainos kreivė pagal plotą; nuotraukos (CLIP ONNX) — tik NN su nuotraukomis |
| `#palyginimas` | Reitingas, išvada, lentelė, segmentai: abu tinklai + kitos grupės Random Forest (~30 %) atskaitai |

Abu tinklai veikia gyvai, jei yra jų svoriai: `models/main/` ir `models/nn_be_nuotrauku/`
(`python models/nn.py --final --exp nn_main nn_be_nuotrauku` arba `docker compose --profile models up --build`).

## Struktūra

```
src/
├── main.tsx, App.tsx          # įėjimas; antraštė su navigacija, scroll-spy, sekcijos
├── styles.scss                # Carbon (tik naudojami komponentai, White tema) + puslapio išdėstymas
├── lib/
│   ├── api.ts, useApi.ts      # API klientas, tipai, kešuojami hook'ai
│   ├── scroll.ts              # sekcijų sąrašas, sklandus slinkimas
│   ├── i18n.tsx               # lietuviški tekstai, skaičių ir valiutos formatai
│   └── content.ts             # modelių aprašymai, duomenų apdorojimo žingsniai, požymių grupės
├── components/                # charts (Carbon Charts), ModelAnimation, ImageHighlights, common, icons
└── sections/                  # Models, Data, Features, Predict, Compare
```

required stuff for ai
