import { GroupedBarChart, LineChart, ScaleTypes, ScatterChart, SimpleBarChart, ChartTheme } from "@carbon/charts-react";
import type { BarChartOptions, LineChartOptions, ScatterChartOptions } from "@carbon/charts-react";
import "@carbon/charts-react/styles.css";
import type { LiveStats, Segment } from "../lib/api";
import { useI18n } from "../lib/i18n";

/** Carbon spalvos (IBM Design Language). */
export const C = {
  blue: "#0f62fe",
  purple: "#8a3ffc",
  teal: "#009d9a",
  magenta: "#d02670",
  cyan: "#1192e8",
  gray: "#a8a8a8",
  green: "#24a148",
  red: "#da1e28",
};
export const SEG_COLOR: Record<Segment, string> = { butai: C.blue, namai: C.purple, sklypai: C.teal, kita: C.magenta };

const BASE = {
  theme: ChartTheme.WHITE,
  toolbar: { enabled: false },
  animations: false,
  resizable: true,
} as const;

export interface BarDatum {
  label: string;
  value: number;
  color?: string;
}

/** Horizontalūs stulpeliai (reitingai, svarba, svoriai); kiekvienas stulpelis gali turėti savo spalvą. */
export function HBars({ data, unit = "%", digits = 2, height }: { data: BarDatum[]; unit?: string; digits?: number; height?: number }) {
  const { num } = useI18n();
  const fmt = (v: number) => `${num(v, digits)}${unit ? " " + unit : ""}`;
  const options: BarChartOptions = {
    ...BASE,
    height: `${height ?? Math.max(160, data.length * 36 + 48)}px`,
    axes: {
      left: { mapsTo: "group", scaleType: ScaleTypes.LABELS },
      bottom: { mapsTo: "value", ticks: { formatter: (v: unknown) => num(Number(v), digits > 1 ? 1 : 0) } },
    },
    color: { scale: Object.fromEntries(data.map((d) => [d.label, d.color ?? C.blue])) },
    legend: { enabled: false },
    tooltip: { valueFormatter: (v: unknown) => fmt(Number(v)) },
    bars: { maxWidth: 24 },
  };
  return <SimpleBarChart data={data.map((d) => ({ group: d.label, value: d.value }))} options={options} />;
}

/** Sugrupuoti vertikalūs stulpeliai (MAPE pagal segmentą keliems modeliams). */
export function Grouped({ rows, series, height = 300 }: {
  rows: { label: string; values: Record<string, number> }[];
  series: { key: string; label: string; color: string }[];
  height?: number;
}) {
  const { num } = useI18n();
  const data = rows.flatMap((r) => series.map((s) => ({ group: s.label, key: r.label, value: r.values[s.key] })));
  const options: BarChartOptions = {
    ...BASE,
    height: `${height}px`,
    axes: {
      left: { mapsTo: "value", ticks: { formatter: (v: unknown) => `${num(Number(v), 0)} %` } },
      bottom: { mapsTo: "key", scaleType: ScaleTypes.LABELS },
    },
    color: { scale: Object.fromEntries(series.map((s) => [s.label, s.color])) },
    tooltip: { valueFormatter: (v: unknown) => `${num(Number(v), 1)} %` },
  };
  return <GroupedBarChart data={data} options={options} />;
}

/** Prognozė vs tikra kaina, log-log ašys, spalva — segmentas. */
export function PredScatter({ points, segLabel }: { points: LiveStats["scatter"]; segLabel: (s: Segment) => string }) {
  const { eur } = useI18n();
  const data = points.map((p) => ({ group: segLabel(p.segment), actual: p.actual, pred: p.pred }));
  const options: ScatterChartOptions = {
    ...BASE,
    height: "400px",
    axes: {
      bottom: { mapsTo: "actual", scaleType: ScaleTypes.LOG, title: "€", domain: [10_000, 50_000_000], ticks: { values: [1e4, 1e5, 1e6, 1e7],  formatter: (v: unknown) => eur(Number(v), true) } },
      left: { mapsTo: "pred", scaleType: ScaleTypes.LOG, domain: [10_000, 50_000_000], ticks: { values: [1e4, 1e5, 1e6, 1e7],  formatter: (v: unknown) => eur(Number(v), true) } },
    },
    points: { radius: 2.5, fillOpacity: 0.45, filled: true },
    color: { scale: Object.fromEntries((["butai", "namai", "sklypai", "kita"] as Segment[]).map((s) => [segLabel(s), SEG_COLOR[s]])) },
    tooltip: { valueFormatter: (v: unknown) => eur(Number(v)) },
  };
  return <ScatterChart data={data} options={options} />;
}

export function Histogram({ data }: { data: LiveStats["histogram"] }) {
  const { num } = useI18n();
  const rows = data.map((d) => ({ group: Math.abs(d.from + 5) <= 15 ? "±20 %" : "> 20 %", key: `${d.from}…${d.to}`, value: d.count }));
  const options: BarChartOptions = {
    ...BASE,
    height: "280px",
    axes: {
      left: { mapsTo: "value", ticks: { formatter: (v: unknown) => num(Number(v), 0) } },
      bottom: { mapsTo: "key", scaleType: ScaleTypes.LABELS, ticks: { rotation: "always" as never } },
    },
    color: { scale: { "±20 %": C.blue, "> 20 %": C.gray } },
    bars: { maxWidth: 40 },
  };
  return <SimpleBarChart data={rows} options={options} />;
}

export function Deciles({ data }: { data: LiveStats["deciles"] }) {
  const { num, eur } = useI18n();
  const rows = data.map((d) => ({ group: "MAPE", key: `D${d.decile}`, value: d.MAPE, range: `${eur(d.lo, true)} – ${eur(d.hi, true)}` }));
  const options: BarChartOptions = {
    ...BASE,
    height: "280px",
    axes: {
      left: { mapsTo: "value", ticks: { formatter: (v: unknown) => `${num(Number(v), 0)} %` } },
      bottom: { mapsTo: "key", scaleType: ScaleTypes.LABELS },
    },
    color: { scale: { MAPE: C.blue } },
    legend: { enabled: false },
    tooltip: {
      valueFormatter: (v: unknown) => `${num(Number(v), 1)} %`,
      customHTML: (d: { key: string; value: number; range: string }[]) =>
        d?.[0] ? `<div class="cds--tooltip-content" style="padding:.5rem">${d[0].key}: ${d[0].range}<br/><strong>${num(d[0].value, 1)} %</strong></div>` : "",
    },
  };
  return <SimpleBarChart data={rows} options={options} />;
}

/** Versijų istorija (test MAPE). */
export function History({ data }: { data: { label: string; value: number }[] }) {
  const { num } = useI18n();
  const options: LineChartOptions = {
    ...BASE,
    height: "280px",
    axes: {
      left: { mapsTo: "value", domain: [20, 32], ticks: { formatter: (v: unknown) => `${num(Number(v), 0)} %` } },
      bottom: { mapsTo: "key", scaleType: ScaleTypes.LABELS },
    },
    color: { scale: { "Test MAPE": C.blue } },
    legend: { enabled: false },
    points: { radius: 5 },
    tooltip: { valueFormatter: (v: unknown) => `${num(Number(v), 2)} %` },
  };
  return <LineChart data={data.map((d) => ({ group: "Test MAPE", key: d.label, value: d.value }))} options={options} />;
}

/** Kainos kreivė keičiant pastato plotą. */
export function AreaCurve({ data }: { data: { indoor: number; price: number }[] }) {
  const { eur, num } = useI18n();
  const options: LineChartOptions = {
    ...BASE,
    height: "260px",
    axes: {
      left: { mapsTo: "value", ticks: { formatter: (v: unknown) => eur(Number(v), true) } },
      bottom: { mapsTo: "key", scaleType: ScaleTypes.LINEAR, ticks: { formatter: (v: unknown) => `${num(Number(v), 0)} m²` } },
    },
    color: { scale: { price: C.blue } },
    legend: { enabled: false },
    curve: "curveMonotoneX",
    tooltip: { valueFormatter: (v: unknown) => eur(Number(v)) },
  };
  return <LineChart data={data.map((d) => ({ group: "price", key: d.indoor, value: d.price }))} options={options} />;
}

/** Teigiama / neigiama žymų įtaka (€). */
export function Diverging({ data }: { data: { label: string; value: number }[] }) {
  const { eur } = useI18n();
  const options: BarChartOptions = {
    ...BASE,
    height: `${Math.max(160, data.length * 34 + 48)}px`,
    axes: {
      left: { mapsTo: "key", scaleType: ScaleTypes.LABELS },
      bottom: { mapsTo: "value", ticks: { formatter: (v: unknown) => eur(Number(v), true) } },
    },
    color: { scale: { "+": C.green, "−": C.red } },
    legend: { enabled: false },
    tooltip: { valueFormatter: (v: unknown) => eur(Number(v)) },
    bars: { maxWidth: 22 },
  };
  return <SimpleBarChart data={data.map((d) => ({ group: d.value >= 0 ? "+" : "−", key: d.label, value: d.value }))} options={options} />;
}
