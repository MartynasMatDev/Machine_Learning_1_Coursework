import { Column, Grid } from "@carbon/react";
import { CheckmarkOutline } from "@carbon/icons-react";
import { DATA_SPLIT, LEAK_RULES } from "../lib/content";
import { CleaningAnimation } from "../components/CleaningAnimation";
import { PhotoAnimation } from "../components/PhotoAnimation";
import { useI18n } from "../lib/i18n";
import { C, HBars } from "../components/charts";
import { Kpi, Panel, SectionHead } from "../components/common";

/** Kaip buvo apdoroti duomenys: valymas, pataisos, padalijimas, nuotraukos, apsauga nuo nutekėjimo. */
export default function Data() {
  const { t } = useI18n();
  return (
    <section id="duomenys" className="page-section alt" aria-label={t("nav.data")}>
      <Grid>
        <Column sm={4} md={8} lg={16}>
          <SectionHead eyebrow={`02 · ${t("nav.data")}`} title={t("data.title")} />
          <p className="section-lead">{t("data.lead")}</p>

          <div className="kpis">
            <Kpi label="Objektų po valymo" value="12 022" hint="iš 12 086 CSV eilučių" />
            <Kpi label="Vietovių" value="226" hint="beveik visos — Costa del Sol" />
            <Kpi label="Nuotraukų" value="212 213" hint="9 730 objektų su nuotraukomis" />
            <Kpi label="Kainos" value="12 tūkst. – 50 mln. €" hint="mediana 475 tūkst. €" />
          </div>

          <h4 className="sub-title">{t("data.flow")}</h4>
          <p className="section-lead" style={{ marginBottom: "1.5rem" }}>Tikros 10 eilučių iš properties.csv: stebėkite, kaip kiekvienas žingsnis ištaiso vis daugiau problemų. Žingsnį galima pasirinkti ir apačioje.</p>
          <CleaningAnimation />

          <div className="cols gap-top">
            <div className="s-8">
              <Panel title={t("data.split")} sub={t("data.split.sub")}>
                <HBars unit="" digits={0} data={DATA_SPLIT.map((d) => ({ ...d, color: d.label.startsWith("Test") ? C.purple : C.blue }))} />
                <p className="helper">Mokymas + 5-fold CV: 10 223 objektai (18 triukšmingų iš mokymo pašalinami) · test: 1 799.</p>
              </Panel>
            </div>
            <div className="s-8">
              <Panel title={t("data.leak")} sub="Kiekvienas žingsnis, kuris „mato“ kainas ar duomenų pasiskirstymą, mokomas tik iš mokymo dalies">
                <ul className="checks">
                  {LEAK_RULES.map((r, i) => (
                    <li key={i}><CheckmarkOutline size={16} />{r}</li>
                  ))}
                </ul>
              </Panel>
            </div>
          </div>

          <h4 className="sub-title">{t("data.images")}</h4>
          <p className="section-lead" style={{ marginBottom: "1.5rem" }}>Kaip viena nuotrauka virsta skaičiais, kuriuos naudoja NN su nuotraukomis: nuo JPG failo iki 512 skaičių vektoriaus, objektų balų, kambario tipo ir spalvų paletės.</p>
          <PhotoAnimation />
        </Column>
      </Grid>
    </section>
  );
}
