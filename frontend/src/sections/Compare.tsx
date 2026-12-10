import { Column, Grid, Table, TableBody, TableCell, TableContainer, TableHead, TableHeader, TableRow } from "@carbon/react";
import { CheckmarkFilled, CircleDash, Misuse, Scales } from "@carbon/icons-react";
import type { ModelInfo, Segment } from "../lib/api";
import { MODEL_TEXT } from "../lib/content";
import { useI18n } from "../lib/i18n";
import { useModels } from "../lib/useApi";
import { C, Grouped, History } from "../components/charts";
import { ErrorBlock, Loading, Panel, SectionHead } from "../components/common";
import { MODEL_ICON } from "../components/icons";

const SEGS: Segment[] = ["butai", "namai", "sklypai", "kita"];

function Leaderboard({ models, primary, best, onPick }: { models: ModelInfo[]; primary: string; best: string; onPick: (id: string) => void }) {
  const { lang, pct, t } = useI18n();
  const ranked = models.filter((m) => m.rank).sort((a, b) => a.rank! - b.rank!);
  const max = Math.max(...ranked.map((m) => m.test!.MAPE));
  return (
    <div className="board" role="list" aria-label={t("home.board.title")}>
      {ranked.map((m) => {
        const Icon = MODEL_ICON[m.id];
        return (
          <button key={m.id} role="listitem" className={`board-row${m.id === primary ? " primary" : m.id === best ? " best" : ""}`} onClick={() => onPick(m.id)}>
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
  const body = () => {
    if (models.error) return <ErrorBlock error={models.error} onRetry={models.reload} />;
    if (!models.data) return <Loading />;
    const { models: list, primary, most_accurate } = models.data;
    const byId = Object.fromEntries(list.map((m) => [m.id, m]));
    const name = (id: string) => MODEL_TEXT[id]?.short[lang] ?? id;
    const ranked = list.filter((m) => m.rank).sort((a, b) => a.rank! - b.rank!);
    const main = byId[primary], best = byId[most_accurate];
    const withSeg = ["nn_main", "nn_be_nuotrauku", "v3_ensemble", "v2_ensemble"].filter((id) => byId[id]?.segments);
    const segColor: Record<string, string> = { nn_main: C.blue, nn_be_nuotrauku: C.gray, v3_ensemble: C.purple, v2_ensemble: C.teal };
    const yn = (v: "yes" | "no" | "partly") => (
      <span className={`yn ${v}`}>
        {v === "yes" ? <CheckmarkFilled size={16} /> : v === "no" ? <Misuse size={16} /> : <CircleDash size={16} />}
        {t(v === "yes" ? "cmp.yes" : v === "no" ? "cmp.no" : "cmp.partly")}
      </span>
    );
    return (
      <div className="cols">
        <div className="s-10">
          <Panel title={t("home.board.title")} sub={`${t("home.board.sub")} · ${t("common.lower_better")}`}>
            <Leaderboard models={list} primary={primary} best={most_accurate} onPick={onPick} />
          </Panel>
        </div>
        <div className="s-6">
          <div className="verdict">
            <Scales size={32} />
            <h4>{t("home.verdict.title")}</h4>
            <p>{t("home.verdict.body", { best: pct(best.test!.MAPE), main: pct(main.test!.MAPE), gap: num(main.test!.MAPE - best.test!.MAPE, 1) })}</p>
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
                  <TableHeader className="num">{t("cmp.col.parts")}</TableHeader>
                  <TableHeader>{t("cmp.tradeoff.photos")}</TableHeader>
                </TableRow>
              </TableHead>
              <TableBody>
                {ranked.map((m) => (
                  <TableRow key={m.id} className={m.id === primary ? "row-primary" : ""}>
                    <TableCell>{m.rank}</TableCell>
                    <TableCell><button className="cds--link" style={{ background: "none", border: 0, padding: 0, cursor: "pointer" }} onClick={() => onPick(m.id)}>{name(m.id)}</button></TableCell>
                    <TableCell>{MODEL_TEXT[m.id]?.kind[lang]}</TableCell>
                    <TableCell className="num"><strong>{m.approximate ? "~" : ""}{pct(m.test?.MAPE)}</strong></TableCell>
                    <TableCell className="num">{pct(m.test?.MdAPE)}</TableCell>
                    <TableCell className="num">{num(m.test?.R2_log, 3)}</TableCell>
                    <TableCell className="num">{MODEL_TEXT[m.id]?.parts}</TableCell>
                    <TableCell>{yn(MODEL_TEXT[m.id].photos)}</TableCell>
                  </TableRow>
                ))}
              </TableBody>
            </Table>
          </TableContainer>
        </div>

        <div className="s-10 gap-top">
          <Panel title={t("cmp.seg")} sub={t("cmp.seg.sub")}>
            <Grouped height={320} rows={SEGS.map((s) => ({ label: t(`seg.${s}`), values: Object.fromEntries(withSeg.map((id) => [id, byId[id].segments![s].MAPE])) }))}
              series={withSeg.map((id) => ({ key: id, label: name(id), color: segColor[id] }))} />
          </Panel>
        </div>
        <div className="s-6 gap-top">
          <Panel title={t("cmp.history")} sub={t("cmp.history.sub")}>
            <History data={[
              { label: "RF*", value: byId.baseline_rf?.test?.MAPE ?? 30 },
              { label: "v1", value: byId.v1_ensemble.test!.MAPE },
              { label: "v2", value: byId.v2_ensemble.test!.MAPE },
              { label: "v3", value: byId.v3_ensemble.test!.MAPE },
              { label: "main", value: main.test!.MAPE },
            ]} />
            <p className="helper">* {t("model.approx")}</p>
          </Panel>
        </div>
      </div>
    );
  };
  return (
    <section id="palyginimas" className="page-section" aria-label={t("nav.compare")}>
      <Grid>
        <Column sm={4} md={8} lg={16}>
          <SectionHead eyebrow={`03 · ${t("nav.compare")}`} title={t("cmp.title")} />
          {body()}
        </Column>
      </Grid>
    </section>
  );
}
