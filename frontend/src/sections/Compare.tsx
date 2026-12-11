import { Column, Grid, Table, TableBody, TableCell, TableContainer, TableHead, TableHeader, TableRow } from "@carbon/react";
import { CheckmarkFilled, CircleDash, Misuse, Scales } from "@carbon/icons-react";
import type { ModelInfo, Segment } from "../lib/api";
import { MODEL_TEXT } from "../lib/content";
import { useI18n } from "../lib/i18n";
import { useModels, useStats } from "../lib/useApi";
import { C, Grouped, HBars } from "../components/charts";
import { ErrorBlock, Loading, Panel, SectionHead } from "../components/common";
import { MODEL_ICON } from "../components/icons";

const SEGS: Segment[] = ["butai", "namai", "sklypai", "kita"];

function Leaderboard({ models, primary, onPick }: { models: ModelInfo[]; primary: string; onPick: (id: string) => void }) {
  const { lang, pct, t } = useI18n();
  const ranked = models.filter((m) => m.rank).sort((a, b) => a.rank! - b.rank!);
  const max = Math.max(...ranked.map((m) => m.test!.MAPE));
  return (
    <div className="board" role="list" aria-label={t("cmp.board")}>
      {ranked.map((m) => {
        const Icon = MODEL_ICON[m.id];
        const ref = m.family === "baseline";
        return (
          <button key={m.id} role="listitem" className={`board-row${m.id === primary ? " primary" : ""}${ref ? " ref" : ""}`}
            onClick={() => !ref && onPick(m.id)} disabled={ref}>
            <span className="br-rank">{String(m.rank).padStart(2, "0")}</span>
            <span className="row" style={{ flexWrap: "nowrap" }}>{Icon && <Icon size={16} />}{MODEL_TEXT[m.id]?.short[lang] ?? m.id}</span>
            <span className="br-track"><span className="br-bar" style={{ width: `${(100 * m.test!.MAPE) / max}%` }} /></span>
            <span className="br-val">{m.approximate ? "~" : ""}{pct(m.test!.MAPE)}</span>
          </button>
        );
      })}
    </div>
  );
}

export default function Compare({ onPick }: { onPick: (id: string) => void }) {
  const { t, lang, pct, num } = useI18n();
  const models = useModels();
  const stats = useStats();
  const body = () => {
    if (models.error) return <ErrorBlock error={models.error} onRetry={models.reload} />;
    if (!models.data) return <Loading />;
    const { models: list, primary } = models.data;
    const byId = Object.fromEntries(list.map((m) => [m.id, m]));
    const name = (id: string) => MODEL_TEXT[id]?.short[lang] ?? id;
    const ranked = list.filter((m) => m.rank).sort((a, b) => a.rank! - b.rank!);
    const main = byId[primary], noImg = byId.nn_be_nuotrauku, rf = byId.baseline_rf;
    const withSeg = ["nn_main", "nn_be_nuotrauku"].filter((id) => byId[id]?.segments);
    const segColor: Record<string, string> = { nn_main: C.blue, nn_be_nuotrauku: C.gray };
    const yn = (v: "yes" | "no" | "partly") => (
      <span className={`yn ${v}`}>
        {v === "yes" ? <CheckmarkFilled size={16} /> : v === "no" ? <Misuse size={16} /> : <CircleDash size={16} />}
        {t(v === "yes" ? "cmp.yes" : v === "no" ? "cmp.no" : "cmp.partly")}
      </span>
    );
    return (
      <div className="cols">
        <div className="s-10">
          <Panel title={t("cmp.board")} sub={`${t("cmp.board.sub")} · ${t("common.lower_better")}`}>
            <Leaderboard models={list} primary={primary} onPick={onPick} />
            {rf && <p className="helper" style={{ marginTop: "0.75rem" }}>Random Forest — {t("cmp.approx")}, tik atskaitos taškas.</p>}
          </Panel>
        </div>
        <div className="s-6">
          <div className="verdict">
            <Scales size={32} />
            <h4>{t("cmp.verdict")}</h4>
            {noImg?.test && main.test && (
              <p>{t("cmp.verdict.body", {
                gap: num(noImg.test.MAPE - main.test.MAPE, 2), with: pct(main.test.MAPE), without: pct(noImg.test.MAPE),
                share: stats.data ? pct(stats.data.photos_better_share, 0) : "—", rf: pct(rf?.test?.MAPE ?? 30, 0),
              })}</p>
            )}
          </div>
        </div>

        <div className="s-16">
          <h4 className="sub-title" style={{ marginTop: "1.5rem" }}>{t("cmp.table")}</h4>
          <TableContainer>
            <Table size="md" useZebraStyles={false}>
              <TableHead>
                <TableRow>
                  <TableHeader>#</TableHeader>
                  <TableHeader>{t("cmp.col.model")}</TableHeader>
                  <TableHeader>{t("cmp.col.kind")}</TableHeader>
                  <TableHeader className="num">{t("metric.MAPE")}</TableHeader>
                  <TableHeader className="num">{t("metric.MdAPE")}</TableHeader>
                  <TableHeader className="num">{t("metric.R2_log")}</TableHeader>
                  <TableHeader className="num">{t("metric.CV")}</TableHeader>
                  <TableHeader className="num">{t("cmp.col.features")}</TableHeader>
                  <TableHeader>{t("cmp.photos")}</TableHeader>
                </TableRow>
              </TableHead>
              <TableBody>
                {ranked.map((m) => (
                  <TableRow key={m.id} className={m.id === primary ? "row-primary" : ""}>
                    <TableCell>{m.rank}</TableCell>
                    <TableCell>
                      {m.family === "baseline" ? name(m.id) : (
                        <button className="cds--link" style={{ background: "none", border: 0, padding: 0, cursor: "pointer" }} onClick={() => onPick(m.id)}>{name(m.id)}</button>
                      )}
                    </TableCell>
                    <TableCell>{MODEL_TEXT[m.id]?.kind[lang]}</TableCell>
                    <TableCell className="num"><strong>{m.approximate ? "~" : ""}{pct(m.test?.MAPE)}</strong></TableCell>
                    <TableCell className="num">{pct(m.test?.MdAPE)}</TableCell>
                    <TableCell className="num">{num(m.test?.R2_log, 3)}</TableCell>
                    <TableCell className="num">{pct(m.cv?.MAPE)}</TableCell>
                    <TableCell className="num">{MODEL_TEXT[m.id]?.features}</TableCell>
                    <TableCell>{yn(MODEL_TEXT[m.id].photos)}</TableCell>
                  </TableRow>
                ))}
              </TableBody>
            </Table>
          </TableContainer>
        </div>

        {withSeg.length > 0 && (
          <div className="s-10 gap-top">
            <Panel title={t("cmp.seg")} sub={t("cmp.seg.sub")}>
              <Grouped height={320} rows={SEGS.map((s) => ({ label: t(`seg.${s}`), values: Object.fromEntries(withSeg.map((id) => [id, byId[id].segments![s].MAPE])) }))}
                series={withSeg.map((id) => ({ key: id, label: name(id), color: segColor[id] }))} />
            </Panel>
          </div>
        )}
        <div className="s-6 gap-top">
          <Panel title={t("cmp.ladder")} sub={t("cmp.ladder.sub")}>
            <HBars unit="%" digits={2} height={220} data={[
              { label: "Random Forest*", value: rf?.test?.MAPE ?? 30, color: "#e0e0e0" },
              ...(noImg?.test ? [{ label: name("nn_be_nuotrauku"), value: noImg.test.MAPE, color: C.gray }] : []),
              { label: name("nn_main"), value: main.test!.MAPE, color: C.blue },
            ]} />
          </Panel>
        </div>
      </div>
    );
  };
  return (
    <section id="palyginimas" className="page-section" aria-label={t("nav.compare")}>
      <Grid>
        <Column sm={4} md={8} lg={16}>
          <SectionHead eyebrow={`05 · ${t("nav.compare")}`} title={t("cmp.title")} />
          {body()}
        </Column>
      </Grid>
    </section>
  );
}
