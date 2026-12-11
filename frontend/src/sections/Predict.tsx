import { useEffect, useMemo, useRef, useState } from "react";
import {
  Button, Column, ComboBox, ContentSwitcher, FileUploaderDropContainer, FilterableMultiSelect, Form, Grid, IconButton, InlineLoading,
  InlineNotification, Switch, Tag, TextArea, TextInput,
} from "@carbon/react";
import { Close, Erase, MagicWand, ChartLineData, Analytics } from "@carbon/icons-react";
import { api, ApiError, type Option, type PredictResult, type PropertyInput } from "../lib/api";
import { EXAMPLE_PROPERTY, MODEL_TEXT } from "../lib/content";
import { useI18n } from "../lib/i18n";
import { store } from "../lib/storage";
import { useOptions } from "../lib/useApi";
import { AreaCurve, Diverging } from "../components/charts";
import { ErrorBlock, Loading, Panel, SectionHead } from "../components/common";
import { ImageHighlightsView } from "../components/ImageHighlights";
import { ColorPaletteView } from "../components/ColorPalette";

interface FormState {
  location: string; kind: string; bedrooms: string; bathrooms: string; indoor: string; outdoor: string;
  features: string[]; description: string;
}
const EMPTY: FormState = { location: "", kind: "Apartment", bedrooms: "", bathrooms: "", indoor: "", outdoor: "", features: [], description: "" };
const EXAMPLE: FormState = {
  ...EXAMPLE_PROPERTY, bedrooms: String(EXAMPLE_PROPERTY.bedrooms), bathrooms: String(EXAMPLE_PROPERTY.bathrooms),
  indoor: String(EXAMPLE_PROPERTY.indoor), outdoor: String(EXAMPLE_PROPERTY.outdoor),
};
const NO_BEDROOM = /^(Plot|Land|Commercial|Restaurant|Office|Shop|Warehouse|Garage|Parking|Storage|Hospitality|Bar|Cafe|Other|Property)/i;

function toNum(s: string): number | null {
  if (!s.trim()) return null;
  const v = Number(s.replace(",", "."));
  return Number.isFinite(v) && v >= 0 ? v : null;
}

function toInput(f: FormState): PropertyInput {
  const bedrooms = toNum(f.bedrooms);
  const title = bedrooms && bedrooms > 0 && !NO_BEDROOM.test(f.kind) ? `${Math.round(bedrooms)} Bedroom ${f.kind}` : f.kind;
  return { location: f.location.trim(), title, bedrooms, bathrooms: toNum(f.bathrooms), indoor: toNum(f.indoor) || null,
    outdoor: toNum(f.outdoor), features: f.features, description: f.description.trim() };
}

function loadForm(): FormState {
  try {
    const s = JSON.parse(store.get("predict.form") ?? "");
    if (s && typeof s.location === "string") return { ...EMPTY, ...s };
  } catch { /* tuščia */ }
  return EMPTY;
}

const optStr = (o: Option | string | null | undefined) => (o == null ? "" : typeof o === "string" ? o : o.value);

const MODELS = ["nn_main", "nn_be_nuotrauku"] as const;

export default function Predict({ model, onModel }: { model: string; onModel: (id: string) => void }) {
  const { t, lang, eur, num, pct } = useI18n();
  const opts = useOptions();
  const [form, setForm] = useState<FormState>(loadForm);
  const [version, setVersion] = useState(0);            // perkuria nevaldomus Carbon laukus (pavyzdys / išvalymas)
  const [files, setFiles] = useState<File[]>([]);
  const [result, setResult] = useState<PredictResult | null>(null);
  const [resultThumbs, setResultThumbs] = useState<string[]>([]);   // prognozei išsiųstų nuotraukų peržiūros
  const [error, setError] = useState<ApiError | null>(null);
  const [busy, setBusy] = useState(false);
  const [touched, setTouched] = useState(false);
  const abort = useRef<AbortController | null>(null);

  useEffect(() => store.set("predict.form", JSON.stringify(form)), [form]);
  const previews = useMemo(() => files.map((f) => URL.createObjectURL(f)), [files]);
  useEffect(() => () => previews.forEach((u) => URL.revokeObjectURL(u)), [previews]);
  useEffect(() => () => resultThumbs.forEach((u) => URL.revokeObjectURL(u)), [resultThumbs]);
  const set = <K extends keyof FormState>(k: K, v: FormState[K]) => setForm((f) => ({ ...f, [k]: v }));
  const reset = (f: FormState) => { setForm(f); setVersion((v) => v + 1); };

  const o = opts.data;
  const current = MODELS.includes(model as (typeof MODELS)[number]) ? model : "nn_main";
  const available = !!o?.available_models.includes(current);
  const usesPhotos = current === "nn_main";
  const valid = form.location.trim().length >= 2 && form.kind.trim().length >= 2;

  const submit = async () => {
    setTouched(true);
    if (!valid || !o) return;
    abort.current?.abort();
    const ctrl = new AbortController();
    abort.current = ctrl;
    setBusy(true);
    setError(null);
    try {
      const sent = o.images_enabled && usesPhotos ? files : [];
      const r = await api.predict(toInput(form), sent, ctrl.signal, current);
      setResult(r);
      setResultThumbs(sent.map((f) => URL.createObjectURL(f)));
    } catch (e) {
      if ((e as Error).name !== "AbortError") setError(e as ApiError);
    } finally {
      if (abort.current === ctrl) setBusy(false);
    }
  };

  const mape = result ? (result.prediction.price_high / result.prediction.price - 1) * 100 : 0;
  const tagItems = o?.feature_tags ?? [];
  const kindItems = o?.title_kinds.slice(0, 40) ?? [];

  return (
    <section id="prognoze" className="page-section alt" aria-label={t("nav.predict")}>
      <Grid>
        <Column sm={4} md={8} lg={16}>
          <SectionHead eyebrow={`04 · ${t("nav.predict")}`} title={t("pr.title")} />
          {o && (
            <div className="model-banner">
              <span className="helper">{t("pr.model")}</span>
              <ContentSwitcher size="md" className="model-switch" selectedIndex={MODELS.indexOf(current as (typeof MODELS)[number])}
                onChange={({ name }) => { if (name) { onModel(String(name)); setResult(null); } }}>
                {MODELS.map((id) => <Switch key={id} name={id} text={MODEL_TEXT[id].short[lang]} />)}
              </ContentSwitcher>
              {!available && (
                <span className="helper">{t("pr.model.fallback", { main: MODEL_TEXT.nn_main.short[lang] })}</span>
              )}
            </div>
          )}
        </Column>
        {opts.error && <Column sm={4} md={8} lg={16}><ErrorBlock error={opts.error} onRetry={opts.reload} /></Column>}
        {!o && !opts.error && <Column sm={4} md={8} lg={16}><Loading /></Column>}
        {o && (
          <>
            <Column sm={4} md={8} lg={9} className="grid-gap">
              <div className="form-panel">
                <Form onSubmit={(e) => { e.preventDefault(); submit(); }} noValidate aria-label={t("pr.title")}>
                  <ComboBox key={`loc${version}`} id="location" titleText={`${t("pr.location")} *`} items={o.locations}
                    itemToString={optStr} allowCustomValue placeholder="Marbella, Costa del Sol"
                    initialSelectedItem={o.locations.find((l) => l.value === form.location) ?? (form.location || undefined)}
                    onChange={({ selectedItem }) => set("location", optStr(selectedItem as Option | string | null))}
                    onInputChange={(v) => set("location", v ?? "")}
                    invalid={touched && form.location.trim().length < 2} invalidText={t("pr.required")} />
                  <ComboBox key={`kind${version}`} id="kind" titleText={`${t("pr.kind")} *`} items={kindItems} itemToString={optStr}
                    initialSelectedItem={kindItems.find((k) => k.value === form.kind)}
                    onChange={({ selectedItem }) => set("kind", optStr(selectedItem as Option | null) || "Apartment")} />
                  <div className="form-2">
                    <TextInput id="bedrooms" type="number" min={0} max={50} labelText={t("common.bedrooms")} value={form.bedrooms} onChange={(e) => set("bedrooms", e.target.value)} />
                    <TextInput id="bathrooms" type="number" min={0} max={50} labelText={t("common.bathrooms")} value={form.bathrooms} onChange={(e) => set("bathrooms", e.target.value)} />
                    <TextInput id="indoor" type="number" min={1} labelText={`${t("common.indoor")}, m²`} value={form.indoor} onChange={(e) => set("indoor", e.target.value)} />
                    <TextInput id="outdoor" type="number" min={0} labelText={`${t("common.outdoor")}, m²`} value={form.outdoor} onChange={(e) => set("outdoor", e.target.value)} />
                  </div>
                  <FilterableMultiSelect key={`tags${version}`} id="tags" titleText={t("pr.tags")} placeholder={t("pr.tags.search")}
                    items={tagItems} itemToString={optStr} selectionFeedback="top-after-reopen"
                    initialSelectedItems={tagItems.filter((x) => form.features.includes(x.value))}
                    onChange={({ selectedItems }) => set("features", (selectedItems ?? []).map((x) => optStr(x as Option)))} />
                  {form.features.length > 0 && (
                    <div className="row" style={{ gap: "0.25rem" }}>
                      {form.features.map((f) => <Tag key={f} type="blue" size="sm">{f}</Tag>)}
                    </div>
                  )}
                  <TextArea id="desc" labelText={t("pr.desc")} rows={4} value={form.description} onChange={(e) => set("description", e.target.value)} />
                  <div>
                    <p className="cds--label">{t("pr.photos")}</p>
                    {!usesPhotos ? (
                      <InlineNotification kind="info" lowContrast hideCloseButton title="" subtitle={t("pr.photos.unused")} />
                    ) : o.images_enabled ? (
                      <>
                        <FileUploaderDropContainer accept={["image/jpeg", "image/png", "image/webp"]} multiple
                          labelText={`${t("pr.photos.add")} — ${t("pr.photos.hint", { n: o.max_images })}`}
                          onAddFiles={(_e, { addedFiles }) => setFiles((cur) => [...cur, ...addedFiles].slice(0, o.max_images))} />
                        {files.length > 0 && (
                          <div className="thumbs">
                            {previews.map((u, i) => (
                              <div key={u} className="thumb">
                                <img src={u} alt={files[i].name} />
                                <IconButton kind="secondary" size="sm" label="×" onClick={() => setFiles((f) => f.filter((_, j) => j !== i))}><Close /></IconButton>
                              </div>
                            ))}
                          </div>
                        )}
                      </>
                    ) : (
                      <InlineNotification kind="info" lowContrast hideCloseButton title="" subtitle={t("pr.photos.off")} />
                    )}
                  </div>
                  <div className="row">
                    <Button type="submit" renderIcon={ChartLineData} disabled={busy}>{t("pr.submit")}</Button>
                    <Button kind="tertiary" renderIcon={MagicWand} onClick={() => reset(EXAMPLE)}>{t("pr.example")}</Button>
                    <Button kind="ghost" renderIcon={Erase} onClick={() => { reset(EMPTY); setFiles([]); setResult(null); setTouched(false); }}>{t("pr.clear")}</Button>
                  </div>
                </Form>
              </div>
            </Column>

            <Column sm={4} md={8} lg={7} className="grid-gap">
              <div className="stack sticky" aria-live="polite">
                {busy && <InlineLoading description={t("common.loading")} />}
                {error && <ErrorBlock error={error} />}
                {!result && !error && (
                  <div className="empty-result">
                    <Analytics size={32} />
                    <p>{t("pr.empty")}</p>
                  </div>
                )}
                {result && (
                  <>
                    <div className="price-tile">
                      <span className="pl">{t("pr.result")}</span>
                      <span className="pv">{eur(result.prediction.price)}</span>
                      <span className="pr">{t("pr.range")}: <strong>{eur(result.prediction.price_low)} – {eur(result.prediction.price_high)}</strong> (±{pct(mape, 1)})</span>
                      <span className="row">
                        <Tag type="high-contrast" size="sm">{MODEL_TEXT[result.model]?.short[lang] ?? result.model}</Tag>
                        <Tag type="high-contrast" size="sm">{t("pr.type")}: {result.prediction.type}</Tag>
                        {result.used_images > 0 && <Tag type="high-contrast" size="sm">{t("pr.used_images", { n: result.used_images })}</Tag>}
                      </span>
                    </div>
                    <Panel title={t("pr.tags_effect")} sub={t("pr.tags_effect.sub")}>
                      {result.explain.tags.length
                        ? <Diverging data={result.explain.tags.slice(0, 12).map((x) => ({ label: x.tag, value: x.delta }))} />
                        : <p className="muted">{t("pr.no_tags")}</p>}
                    </Panel>
                    {result.explain.area_curve.length > 0 && (
                      <Panel title={t("pr.area")} sub={`${t("pr.area.sub")} · įvesta: ${num(toNum(form.indoor))} m²`}>
                        <AreaCurve data={result.explain.area_curve} />
                      </Panel>
                    )}
                    {result.image_highlights && (
                      <Panel title={t("pr.imgfeat")}><ImageHighlightsView h={result.image_highlights} /></Panel>
                    )}
                    {result.color_palette && (
                      <Panel title={lang === "lt" ? "Spalvų paletė" : "Colour palette"}
                        sub={lang === "lt" ? "K-means (K = 5) kiekvienai nuotraukai — iš jų gaunami modelio spalvų požymiai"
                          : "K-means (K = 5) per photo — the model's colour features are derived from these"}>
                        <ColorPaletteView p={result.color_palette} thumbs={resultThumbs} />
                      </Panel>
                    )}
                  </>
                )}
              </div>
            </Column>
          </>
        )}
      </Grid>
    </section>
  );
}
