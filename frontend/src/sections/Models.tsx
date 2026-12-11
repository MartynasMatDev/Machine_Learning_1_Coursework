import { Button, ClickableTile, Column, Grid, Tag } from "@carbon/react";
import { ArrowRight } from "@carbon/icons-react";
import { MODEL_ICON } from "../components/icons";
import { NetworkAnimation } from "../components/ModelAnimation";
import type { ModelInfo, ModelsResponse, Segment } from "../lib/api";
import { GROUP_NAMES, imageFeatureLabel, MODEL_TEXT } from "../lib/content";
import { useI18n } from "../lib/i18n";
import { useModels, useStats } from "../lib/useApi";
import { C, Deciles, Grouped, HBars, Histogram, PredScatter } from "../components/charts";
import { ErrorBlock, Kpi, Loading, Panel, SectionHead } from "../components/common";

const SEGS: Segment[] = ["butai", "namai", "sklypai", "kita"];
/** Pasirinkimo plytelės: du dideli blokai — NN su nuotraukomis ir NN be nuotraukų. */
const TILES = ["nn_main", "nn_be_nuotrauku"];

function ModelTile({ m, mostAccurate, selected, onSelect }: {
  m: ModelInfo; mostAccurate: string; selected: boolean; onSelect: () => void;
}) {
  const { t, lang, pct } = useI18n();
  const txt = MODEL_TEXT[m.id];
  const Icon = MODEL_ICON[m.id];
  return (
    <ClickableTile className={`model-tile featured${selected ? " selected" : ""}`} onClick={onSelect} aria-pressed={selected}>
      <span className="mt-top">
        {Icon && <Icon size={32} />}
        {m.rank && <span className="mt-rank">#{m.rank}</span>}
      </span>
      <span className="mt-kind">{txt.kind[lang]}</span>
      <span className="mt-name">{txt.short[lang]}</span>
      <span className="mt-tagline">{txt.tagline[lang]}</span>
      <span className="mt-metric">
        {pct(m.test?.MAPE)}<small>{t("metric.MAPE")}</small>
      </span>
      <ModelTags m={m} mostAccurate={mostAccurate} />
    </ClickableTile>
  );
}

export function ModelTags({ m, mostAccurate }: { m: ModelInfo; mostAccurate: string }) {
  const { t } = useI18n();
  return (
    <span className="row">
      {m.primary && <Tag type="blue" size="sm">{t("common.main")}</Tag>}
      {m.id === mostAccurate && <Tag type="purple" size="sm">{t("common.best")}</Tag>}
      {m.live ? <Tag type="green" size="sm">{t("common.live")}</Tag> : <Tag type="gray" size="sm">{t("common.archived")}</Tag>}
    </span>
  );
}

function Steps({ id }: { id: string }) {
  const { lang } = useI18n();
  return (
    <ol className="steps">
      {MODEL_TEXT[id].steps.map((s, i) => (
        <li key={i} className="step">
          <span className="step-n">{String(i + 1).padStart(2, "0")}</span>
          <div>
            <h5>{s.title[lang]}</h5>
            <p>{s.body[lang]}</p>
          </div>
        </li>
      ))}
    </ol>
  );
}

/** Gyva test statistika pasirinktam tinklui (lyginant su kitu tinklu). */
function Live({ m, data }: { m: ModelInfo; data: ModelsResponse }) {
  const { t, lang, pct, num } = useI18n();
  const stats = useStats();
  if (stats.error) return <ErrorBlock error={stats.error} onRetry={stats.reload} />;
  if (!stats.data) return <Loading />;
  const st = stats.data;
  const s = st.models[m.id];
  if (!s) return <p className="helper gap-top">{t("model.not_live")}</p>;
  const main = st.models.nn_main, noImg = st.models.nn_be_nuotrauku;
  const series = [
    { key: "nn_main", label: MODEL_TEXT.nn_main.short[lang], color: C.blue },
    { key: "nn_be_nuotrauku", label: MODEL_TEXT.nn_be_nuotrauku.short[lang], color: C.gray },
  ].filter((x) => st.models[x.key]);
  return (
    <>
      <h4 className="sub-title">{t("model.photos")}</h4>
      <p className="section-lead" style={{ marginBottom: "1.5rem" }}>{t("model.photos.sub")}</p>
      <div className="cols">
        <div className="s-6">
          <div className="kpis">
            <Kpi label={t("model.photos.with")} value={pct(main?.metrics.MAPE)} />
            <Kpi label={t("model.photos.without")} value={pct(noImg?.metrics.MAPE)} />
            <Kpi label={t("metric.within10")} value={pct(s.metrics.within10, 0)} />
            <Kpi label={t("metric.within20")} value={pct(s.metrics.within20, 0)} hint={`${pct(st.photos_better_share, 0)} ${t("model.photos.share")}`} />
          </div>
        </div>
        <div className="s-10">
          <Panel title={t("model.segments")} sub={`${t("model.segments.sub")} · ${t("model.vs_other")}`}>
            <Grouped height={260} series={series}
              rows={SEGS.map((k) => ({ label: t(`seg.${k}`), values: Object.fromEntries(series.map((x) => [x.key, st.models[x.key].segments[k].MAPE])) }))} />
          </Panel>
        </div>
        <div className="s-10">
          <Panel title={t("model.scatter")} sub={`${t("model.scatter.sub")} · ${t("common.test_set")}`}>
            <PredScatter points={s.scatter} segLabel={(k) => t(`seg.${k}`)} />
          </Panel>
        </div>
        <div className="s-6">
          <Panel title={t("model.hist")} sub={t("model.hist.sub")}>
            <Histogram data={s.histogram} />
          </Panel>
        </div>
        <div className={m.group_importance ? "s-8" : "s-16"}>
          <Panel title={t("model.deciles")} sub={t("model.deciles.sub")}>
            <Deciles data={s.deciles} />
          </Panel>
        </div>
        {m.group_importance && (
          <div className="s-8">
            <Panel title={t("model.groups")} sub={t("model.groups.sub")}>
              <HBars unit={t("common.pp")} digits={1} data={m.group_importance.map((g) => ({
                label: GROUP_NAMES[g.group]?.[lang] ?? g.group, value: g.delta,
                color: g.group.startsWith("image") || g.group === "colors" ? C.purple : C.blue,
              }))} />
            </Panel>
          </div>
        )}
        {m.image_feature_importance && (
          <div className="s-16">
            <Panel title={t("model.imgfeat")} sub={t("model.imgfeat.sub")}>
              <HBars unit={t("common.pp")} digits={3} data={m.image_feature_importance.map((f) => ({
                label: imageFeatureLabel(f.feature, lang), value: f.delta, color: C.purple,
              }))} />
            </Panel>
          </div>
        )}
      </div>
      {m.primary && (
        <p className="helper" style={{ marginTop: "0.5rem" }}>
          {num(data.live.n_params)} {t("model.params")} · {data.live.seeds} {t("model.seeds")}
        </p>
      )}
    </>
  );
}

function Detail({ m, data, onPredict }: { m: ModelInfo; data: ModelsResponse; onPredict: (id: string) => void }) {
  const { t, lang, pct, num } = useI18n();
  const txt = MODEL_TEXT[m.id];
  const main = data.models.find((x) => x.primary)!;
  const delta = m.test && main.test ? m.test.MAPE - main.test.MAPE : null;
  return (
    <div className="detail" id="modelio-aprasas" aria-live="polite">
      <div className="detail-head">
        <div>
          <p className="section-eyebrow">{txt.kind[lang]}{m.date && ` · ${m.date}`}</p>
          <h3>{txt.name[lang]}</h3>
          <p>{txt.tagline[lang]}</p>
          <div className="row" style={{ marginTop: "1rem" }}><ModelTags m={m} mostAccurate={data.most_accurate} />
            {m.rank && <Tag type="outline" size="sm">{t("common.rank")} #{m.rank}</Tag>}</div>
        </div>
        {m.live && <Button renderIcon={ArrowRight} onClick={() => onPredict(m.id)}>{t("model.try")}</Button>}
      </div>

      <div className="kpis">
        <Kpi label={t("metric.MAPE")} value={pct(m.test?.MAPE)} hint={t("metric.MAPE.hint")} />
        <Kpi label={t("metric.MdAPE")} value={pct(m.test?.MdAPE)} hint={t("metric.MdAPE.hint")} />
        <Kpi label={t("metric.R2_log")} value={num(m.test?.R2_log, 3)} hint={t("metric.R2_log.hint")} />
        <Kpi label={t("metric.CV")} value={pct(m.cv?.MAPE)} hint={t("metric.CV.hint")} />
        {!m.primary && delta != null && (
          <Kpi label={t("model.vs_main")} value={`${delta > 0 ? "+" : ""}${num(delta, 2)} ${t("common.pp")}`}
            hint={delta > 0 ? "blogiau už pagrindinį" : "geriau už pagrindinį"} />
        )}
      </div>

      <h4 className="sub-title">{t("model.how")}</h4>
      <Steps id={m.id} />
      <h4 className="sub-title">{t("model.anim")}</h4>
      <NetworkAnimation key={m.id} images={m.id === "nn_main"} />

      <Live m={m} data={data} />
    </div>
  );
}

export default function Models({ selected, onSelect, onPredict }: {
  selected: string; onSelect: (id: string) => void; onPredict: (id: string) => void;
}) {
  const { t } = useI18n();
  const models = useModels();
  return (
    <section id="modeliai" className="page-section first" aria-label={t("nav.models")}>
      <Grid>
        <Column sm={4} md={8} lg={16}>
          <SectionHead eyebrow={`01 · ${t("nav.models")}`} title={t("home.title")} />
          {models.error && <ErrorBlock error={models.error} onRetry={models.reload} />}
          {!models.data && !models.error && <Loading />}
          {models.data && (() => {
            const d = models.data;
            const byId = Object.fromEntries(d.models.map((m) => [m.id, m]));
            const current = TILES.includes(selected) && byId[selected] ? byId[selected] : byId[d.primary];
            return (
              <>
                <div className="stage">
                  {TILES.filter((id) => byId[id]).map((id) => (
                    <ModelTile key={id} m={byId[id]} mostAccurate={d.most_accurate} selected={current.id === id}
                      onSelect={() => { onSelect(id); requestAnimationFrame(() => document.getElementById("modelio-aprasas")?.scrollIntoView({ behavior: "smooth", block: "start" })); }} />
                  ))}
                </div>
                <Detail m={current} data={d} onPredict={onPredict} />
              </>
            );
          })()}
        </Column>
      </Grid>
    </section>
  );
}
