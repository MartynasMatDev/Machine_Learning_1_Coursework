# Duomenų analizė (EDA)

Sugeneruota `python analysis/eda.py`. Duomenys: *Real Estate Southern Spain 2024* (Zenodo), po valymo
**12 022 objektų**, 226 vietovės (beveik visos — Costa del Sol).

## Pagrindinės išvados

1. **Kainos labai asimetriškos** — nuo 12 tūkst. € iki 50,0 mln. €, mediana 475 tūkst. €
   (asimetrijos koeficientas 7,7; po logaritmavimo 0,57). Todėl modeliuojama `log(kaina)`,
   o pagrindinė metrika — santykinė paklaida MAPE.
2. **Duomenų klaida:** 1 711 objektų be „N Bedroom“ pavadinime (sklypai, komercinės patalpos, studijos)
   CSV faile turi **pasislinkusius stulpelius** — „miegamųjų“ lauke įrašytas plotas (iki 9 700 000).
   `models/prepare.py` tai atstato; sklypams vienintelis skaičius traktuojamas kaip *sklypo*, ne pastato plotas.
3. **Tipai:** apartment 4 227, villa 2 713, townhouse 1 598, penthouse 1 324, plot 874, finca 419, commercial 406, other 266, duplex 89, parking 66, studio 40. Sklypai ir komercinės patalpos — mažuma, bet jų
   kainos sklaida didžiausia (žr. 2 pav.).
4. **Vieta lemia daug:** gyvenamųjų objektų kainos už m² mediana 3 396 €, o brangiausioje vietovėje
   (The Golden Mile) — 7 397 €/m².
5. **Stipriausi skaitiniai požymiai** (Spearman su log kaina): pastato plotas 0,78, vonios 0,76, miegamieji 0,66, sklypo plotas 0,41.
6. **Žymos:** labiausiai su aukštesne kaina susijusios „games room“ (+333 %), „u f heating climate control“ (+293 %), „staff accommodation“ (+289 %);
   su žemesne — „communal pool“ (-48 %), „cheap“ (-47 %), „communal garden“ (-44 %).
7. **Nuotraukos:** 9 730 objektų turi nuotraukų (iš viso 212 213); modeliui imamos pirmos 16.
8. **Geografija:** 99,7 % objektų priskirti savivaldybei su koordinatėmis (GeoNames).

## Grafikai

**1. Kainų pasiskirstymas** — log skalėje beveik simetriškas, todėl modeliuojama log(kaina).

![](figures/eda_01_kainu_pasiskirstymas.png)

**2. Kaina pagal tipą** — vilos brangiausios; sklypų, komercinių ir „other“ sklaida didžiausia.

![](figures/eda_02_kaina_pagal_tipa.png)

**3. Kaina už m² pagal vietovę** — Golden Mile ir Puerto Banús beveik dvigubai brangesni už vidurkį.

![](figures/eda_03_kaina_uz_m2_vietoves.png)

**4. Trūkstamos reikšmės** — išorės plotas dažnai nenurodytas; trūkstami plotai dalinai užpildomi iš aprašymų.

![](figures/eda_04_trukstamos_reiksmes.png)

**5. Duomenų klaida** — objektams be miegamųjų „bedrooms“ stulpelyje yra plotas (oranžinė), todėl reikėjo pataisos.

![](figures/eda_05_stulpeliu_poslinkis.png)

**6. Skaitinių požymių ryšys su kaina** — plotas ir kambarių skaičius stipriausi; arčiau Marbeljos — brangiau.

![](figures/eda_06_koreliacijos.png)

**7. Žymų sąsaja su kaina** — prabangos žymos (baseinas, žaidimų kambarys, „domotics“) siejasi su kelis kartus didesne kaina.

![](figures/eda_07_zymu_itaka.png)

**8. Nuotraukų skaičius** — dauguma objektų turi 20–30 nuotraukų.

![](figures/eda_08_nuotrauku_skaicius.png)

**9. Savivaldybės** — didžiausia pasiūla Marbelloje, Esteponoje, Mijas; brangiausia Benahavís ir Marbella.

![](figures/eda_09_savivaldybes.png)

**10. Plotas ir kaina** — beveik tiesinis ryšys log–log skalėje, bet su didele sklaida (vieta, būklė, vaizdas).

![](figures/eda_10_plotas_ir_kaina.png)
