import { Button, ClickableTile, Column, Grid, Tag } from "@carbon/react";
import { MODEL_ICON } from "../components/icons";
import { EnsembleAnimation, NetworkAnimation } from "../components/ModelAnimation";
import { ArrowRight } from "@carbon/icons-react";
import type { ModelInfo, ModelsResponse, Segment } from "../lib/api";
import { GROUP_NAMES, imageFeatureLabel, MODEL_TEXT } from "../lib/content";
import { useI18n } from "../lib/i18n";
import { scrollToId } from "../lib/scroll";
import { useModels, useStats } from "../lib/useApi";
import { C, Deciles, Grouped, HBars, Histogram, PredScatter } from "../components/charts";
import { ErrorBlock, Kpi, Loading, Panel, SectionHead } from "../components/common";

const SEGS: Segment[] = ["butai", "namai", "sklypai", "kita"];
/** Pasirinkimo plytelės: pagrindinis modelis per vidurį, aplink — kiti. */
const LEFT = ["v1_ensemble", "v2_ensemble"];
const RIGHT = ["v3_ensemble", "nn_be_nuotrauku"];

function ModelTile({ m, mostAccurate, featured, selected, onSelect }: {
  m: ModelInfo; mostAccurate: string; featured?: boolean; selected: boolean; onSelect: () => void;
}) {
  const { t, lang, pct } = useI18n();
  const txt = MODEL_TEXT[m.id];
  const Icon = MODEL_ICON[m.id];
  return (
    <ClickableTile className={`model-tile${featured ? " featured" : ""}${selected ? " selected" : ""}`} onClick={onSelect} aria-pressed={selected}>
      <span className="mt-top">
        {Icon && <Icon size={featured ? 32 : 24} />}
        {m.rank && <span className="mt-rank">#{m.rank}</span>}
      </span>
      <span className="mt-kind">{txt.kind[lang]}</span>
      <span className="mt-name">{txt.short[lang]}</span>
      {featured && <span className="mt-tagline">{txt.tagline[lang]}</span>}
      <span className="mt-metric">
        {m.approximate ? "~" : ""}{pct(m.test?.MAPE)}<small>{t("metric.MAPE")}</small>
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
  const txt = MODEL_TEXT[id];
  return (
    <div>
      <ol className="steps">
        {txt.steps.map((s, i) => (
          <li key={i} className="step">
            <span className="step-n">{String(i + 1).padStart(2, "0")}</span>
            <div>
              <h5>{s.title[lang]}</h5>
              <p>{s.body[lang]}</p>
            </div>
          </li>
        ))}
      </ol>
    </div>
  );
}

function MainLive({ data }: { data: ModelsResponse }) {
  const { t, lang, pct, num } = useI18n();
  const stats = useStats();
  const m = data.models.find((x) => x.id === "nn_main")!;
  if (stats.error) return <ErrorBlock error={stats.error} onRetry={stats.reload} />;
  if (!stats.data) return <Loading />;
  const s = stats.data;
  return (
    <>
      <h4 className="sub-title">{t("model.photos")}</h4>
      <p className="section-lead" style={{ marginBottom: "1.5rem" }}>{t("model.photos.sub")}</p>
      <div className="cols">
        <div className="s-6">
          <div className="kpis">
            <Kpi label={t("model.photos.with")} value={pct(s.metrics.MAPE)} />
            <Kpi label={t("model.photos.without")} value={pct(s.blind_metrics.MAPE)} />
            <Kpi label={t("metric.within10")} value={pct(s.metrics.within10, 0)} />
            <Kpi label={t("metric.within20")} value={pct(s.metrics.within20, 0)} hint={`${pct(s.photos_better_share, 0)} ${t("model.photos.share")}`} />
          </div>
        </div>
        <div className="s-10">
          <Panel title={t("model.segments")} sub={t("model.segments.sub")}>
            <Grouped height={260} rows={SEGS.map((k) => ({ label: t(`seg.${k}`), values: { w: s.segments[k].MAPE, b: s.segments[k].MAPE_blind ?? 0 } }))}
              series={[{ key: "w", label: t("model.photos.with"), color: C.blue }, { key: "b", label: t("model.photos.without"), color: C.gray }]} />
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
        <div className="s-8">
          <Panel title={t("model.deciles")} sub={t("model.deciles.sub")}>
            <Deciles data={s.deciles} />
          </Panel>
        </div>
        <div className="s-8">
          <Panel title={t("model.groups")} sub={t("model.groups.sub")}>
            <HBars unit={t("common.pp")} digits={1} data={(m.group_importance ?? []).map((g) => ({
              label: GROUP_NAMES[g.group]?.[lang] ?? g.group, value: g.delta,
              color: g.group.startsWith("image") || g.group === "colors" ? C.purple : C.blue,
            }))} />
          </Panel>
        </div>
        <div className="s-16">
          <Panel title={t("model.imgfeat")} sub={t("model.imgfeat.sub")}>
            <HBars unit={t("common.pp")} digits={3} data={(m.image_feature_importance ?? []).map((f) => ({
              label: imageFeatureLabel(f.feature, lang), value: f.delta, color: C.purple,
            }))} />
          </Panel>
          <p className="helper" style={{ marginTop: "0.5rem" }}>
            {num(data.live.n_params)} {t("model.params")} · {data.live.seeds} {t("model.seeds")}
          </p>
        </div>
      </div>
    </>
  );
}

function EnsembleDetails({ m, main }: { m: ModelInfo; main: ModelInfo }) {
  const { t, num, lang } = useI18n();
  const exps = m.experiments ?? [];
  const best = exps.length ? Math.min(...exps.map((e) => e.MAPE)) : 0;
  return (
    <div className="cols gap-top">
      {m.components && (
        <div className="s-8">
          <Panel title={t("model.components")} sub={t("model.components.sub")}>
            <HBars unit="%" digits={0} data={m.components.map((x) => ({ label: x.name, value: x.weight * 100, color: x.name.startsWith("nn_") ? C.purple : C.blue }))} />
            {m.segment_multipliers && (
              <div className="row gap-top">
                <span className="helper">{t("model.multipliers")}:</span>
                {SEGS.map((k) => <Tag key={k} type="cool-gray" size="sm">{t(`seg.${k}`)} ×{num(m.segment_multipliers![k], 2)}</Tag>)}
              </div>
            )}
            {!m.segment_multipliers && m.global_multiplier && (
              <div className="row gap-top"><span className="helper">{t("model.multipliers")}:</span><Tag type="cool-gray" size="sm">×{num(m.global_multiplier, 3)}</Tag></div>
            )}
          </Panel>
        </div>
      )}
      {m.segments && (
        <div className="s-8">
          <Panel title={t("model.segments")} sub={`${t("model.segments.sub")} · ${t("model.vs_main")}`}>
            <Grouped rows={SEGS.map((k) => ({ label: t(`seg.${k}`), values: { self: m.segments![k].MAPE, main: main.segments?.[k]?.MAPE ?? 0 } }))}
              series={[{ key: "self", label: MODEL_TEXT[m.id].short[lang], color: C.purple }, { key: "main", label: MODEL_TEXT.nn_main.short[lang], color: C.blue }]} />
          </Panel>
        </div>
      )}
      {exps.length > 0 && (
        <div className="s-16">
          <Panel title={t("model.experiments")} sub={t("model.experiments.sub")}>
            <HBars unit="%" digits={2} data={exps.map((e) => ({ label: e.exp, value: e.MAPE, color: e.MAPE === best ? C.blue : e.model === "nn" ? C.purple : C.gray }))} />
          </Panel>
        </div>
      )}
    </div>
  );
}

function Detail({ m, data }: { m: ModelInfo; data: ModelsResponse }) {
  const { t, lang, pct, num } = useI18n();
  const txt = MODEL_TEXT[m.id];
  const main = data.models.find((x) => x.primary)!;
  const isNN = m.family === "nn";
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
        {m.live && <Button renderIcon={ArrowRight} onClick={() => scrollToId("prognoze")}>{t("model.try")}</Button>}
      </div>

      {!m.live && <p className="helper" style={{ marginBottom: "1.5rem" }}>{m.approximate ? t("model.approx") : t("model.not_live")}</p>}

      <div className="kpis">
        <Kpi label={t("metric.MAPE")} value={`${m.approximate ? "~" : ""}${pct(m.test?.MAPE)}`} hint={t("metric.MAPE.hint")} />
        <Kpi label={t("metric.MdAPE")} value={pct(m.test?.MdAPE)} hint={t("metric.MdAPE.hint")} />
        <Kpi label={t("metric.R2_log")} value={num(m.test?.R2_log, 3)} hint={t("metric.R2_log.hint")} />
        <Kpi label={isNN ? t("metric.CV") : t("metric.OOF")} value={pct(m.cv?.MAPE)} hint={t("metric.CV.hint")} />
        {!m.primary && delta != null && (
          <Kpi label={t("model.vs_main")} value={`${delta > 0 ? "+" : ""}${num(delta, 2)} ${t("common.pp")}`}
            hint={delta > 0 ? (lang === "lt" ? "blogiau už pagrindinį" : "worse than main") : (lang === "lt" ? "geriau už pagrindinį" : "better than main")} />
        )}
      </div>

      <h4 className="sub-title">{t("model.how")}</h4>
      <Steps id={m.id} />
      {(isNN || m.components) && (
        <>
          <h4 className="sub-title">{t("model.anim")}</h4>
          {isNN ? <NetworkAnimation key={m.id} images={m.id === "nn_main"} /> : <EnsembleAnimation key={m.id} m={m} />}
        </>
      )}

      {m.id === "nn_main" && <MainLive data={data} />}
      {m.id === "nn_be_nuotrauku" && m.segments && (
        <div className="cols gap-top">
          <div className="s-16">
            <Panel title={t("model.segments")} sub={`${t("model.segments.sub")} · ${t("model.vs_main")}`}>
              <Grouped rows={SEGS.map((k) => ({ label: t(`seg.${k}`), values: { self: m.segments![k].MAPE, main: main.segments?.[k]?.MAPE ?? 0 } }))}
                series={[{ key: "self", label: txt.short[lang], color: C.gray }, { key: "main", label: MODEL_TEXT.nn_main.short[lang], color: C.blue }]} />
            </Panel>
          </div>
        </div>
      )}
      {m.family === "ensemble" && <EnsembleDetails m={m} main={main} />}
    </div>
  );
}

export default function Models({ selected, onSelect }: { selected: string; onSelect: (id: string) => void }) {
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
            const current = byId[selected] ?? byId[d.primary];
            const tile = (id: string, featured = false) => byId[id] && (
              <ModelTile key={id} m={byId[id]} mostAccurate={d.most_accurate} featured={featured} selected={current.id === id}
                onSelect={() => { onSelect(id); requestAnimationFrame(() => document.getElementById("modelio-aprasas")?.scrollIntoView({ behavior: "smooth", block: "start" })); }} />
            );
            return (
              <>
                <div className="stage">
                  <div className="stage-side">{LEFT.map((id) => tile(id))}</div>
                  <div className="stage-center">{tile(d.primary, true)}</div>
                  <div className="stage-side">{RIGHT.map((id) => tile(id))}</div>
                </div>
                <Detail m={current} data={d} />
              </>
            );
          })()}
        </Column>
      </Grid>
    </section>
  );
}
