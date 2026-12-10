import { Column, Grid, Table, TableBody, TableCell, TableContainer, TableHead, TableHeader, TableRow, Tag } from "@carbon/react";
import { FEATURE_GROUPS, FEATURE_PREP, FEATURE_TOTALS } from "../lib/content";
import { useI18n } from "../lib/i18n";
import { C, HBars } from "../components/charts";
import { Kpi, Panel, SectionHead } from "../components/common";

/** Kiek požymių naudoja kiekvienas tinklas ir kaip jie gauti. */
export default function Features() {
  const { t, num } = useI18n();
  const T = FEATURE_TOTALS;
  return (
    <section id="pozymiai" className="page-section" aria-label={t("nav.features")}>
      <Grid>
        <Column sm={4} md={8} lg={16}>
          <SectionHead eyebrow={`03 · ${t("nav.features")}`} title={t("feat.title")} />
          <p className="section-lead">
            {t("feat.lead", { with: T.with, withNum: T.withNum, without: T.without, withoutNum: T.withoutNum, cat: T.cat })}
          </p>

          <div className="kpis">
            <Kpi tone="accent" label="NN su nuotraukomis" value={`${T.with} požymiai`} hint={`+ iki 16 nuotraukų × 512 CLIP skaičių`} />
            <Kpi label="NN be nuotraukų" value={`${T.without} požymis`} hint={`${T.with - T.without} nuotraukų požymių mažiau`} />
            <Kpi label="Iš nuotraukų" value={num(T.image)} hint="CLIP objektai, kambariai, kokybė, spalvos" />
            <Kpi label="Tinklo įėjimų (su trūkumo žymėmis)" value="475" hint={`${T.withNum} skaitinių → 475 + ${T.cat} embedding'ai`} />
          </div>

          <div className="cols gap-top">
            <div className="s-7">
              <Panel title={t("feat.chart")} sub={t("feat.chart.sub")}>
                <HBars unit="" digits={0} height={420}
                  data={FEATURE_GROUPS.map((g) => ({ label: g.name, value: g.n, color: g.image ? C.purple : C.blue }))} />
              </Panel>
            </div>
            <div className="s-9">
              <Panel title={t("feat.prep")} sub="models/features.py → Prep (fit tik ant mokymo duomenų)">
                <ol className="steps compact">
                  {FEATURE_PREP.map((p, i) => (
                    <li key={i} className="step">
                      <span className="step-n">{String(i + 1).padStart(2, "0")}</span>
                      <div><p>{p}</p></div>
                    </li>
                  ))}
                </ol>
              </Panel>
            </div>
          </div>

          <h4 className="sub-title">{t("feat.table")}</h4>
          <TableContainer>
            <Table size="md" useZebraStyles={false}>
              <TableHead>
                <TableRow>
                  <TableHeader>{t("feat.col.group")}</TableHeader>
                  <TableHeader className="num">{t("feat.col.n")}</TableHeader>
                  <TableHeader>{t("feat.col.how")}</TableHeader>
                  <TableHeader>{t("feat.col.src")}</TableHeader>
                  <TableHeader>{t("feat.col.used")}</TableHeader>
                </TableRow>
              </TableHead>
              <TableBody>
                {FEATURE_GROUPS.map((g) => (
                  <TableRow key={g.key}>
                    <TableCell><strong>{g.name}</strong></TableCell>
                    <TableCell className="num"><strong>{g.n}</strong></TableCell>
                    <TableCell className="wrap">{g.how}</TableCell>
                    <TableCell>{g.src}</TableCell>
                    <TableCell>
                      <span className="row" style={{ flexWrap: "nowrap" }}>
                        <Tag type="blue" size="sm">su nuotr.</Tag>
                        {!g.image && <Tag type="gray" size="sm">be nuotr.</Tag>}
                      </span>
                    </TableCell>
                  </TableRow>
                ))}
                <TableRow className="row-primary">
                  <TableCell><strong>Nuotraukų vektoriai</strong></TableCell>
                  <TableCell className="num"><strong>16 × 512</strong></TableCell>
                  <TableCell className="wrap">Kiekvienos iš iki 16 nuotraukų CLIP ViT-B/32 embedding'as → gated attention MIL dėmesio šaka (ne lentelės stulpeliai).</TableCell>
                  <TableCell>Nuotraukos</TableCell>
                  <TableCell><Tag type="blue" size="sm">su nuotr.</Tag></TableCell>
                </TableRow>
                <TableRow>
                  <TableCell><strong>Iš viso</strong></TableCell>
                  <TableCell className="num"><strong>{T.with} / {T.without}</strong></TableCell>
                  <TableCell className="wrap">NN su nuotraukomis / NN be nuotraukų ({T.withNum} / {T.withoutNum} skaitinių + {T.cat} kategoriniai).</TableCell>
                  <TableCell />
                  <TableCell />
                </TableRow>
              </TableBody>
            </Table>
          </TableContainer>
        </Column>
      </Grid>
    </section>
  );
}
