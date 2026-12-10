export type Segment = "butai" | "namai" | "sklypai" | "kita";

export interface Metrics {
  MAPE: number;
  MdAPE?: number;
  MAE?: number;
  RMSE_log?: number;
  R2_log?: number;
  R2?: number;
}

export interface SegmentStat {
  n: number;
  MAPE: number;
  MAPE_blind?: number;
}

export interface Experiment {
  exp: string;
  model: string;
  opts: string | null;
  MAPE: number;
  MdAPE: number | null;
  R2_log: number | null;
}

export interface ModelInfo {
  id: string;
  family: "nn" | "ensemble" | "baseline";
  version: string;
  date: string | null;
  live: boolean;
  primary: boolean;
  rank?: number;
  approximate?: boolean;
  test: Metrics | null;
  cv: Metrics | null;
  segments: Record<Segment, SegmentStat> | null;
  components: { name: string; weight: number }[] | null;
  segment_multipliers?: Record<Segment, number> | null;
  global_multiplier?: number | null;
  experiments?: Experiment[];
  group_importance?: { group: string; delta: number }[];
  image_feature_importance?: { feature: string; delta: number }[];
}

export interface ModelsResponse {
  models: ModelInfo[];
  primary: string;
  most_accurate: string;
  live: { n_params: number; seeds: number; manifest: { created?: string; n_train?: number; hp?: Record<string, unknown> } };
}

export interface LiveStats {
  n: number;
  metrics: { MAPE: number; MdAPE: number; R2_log: number; MAE: number; within10: number; within20: number; bias_median: number };
  blind_metrics: { MAPE: number; MdAPE: number; within20: number };
  photos_better_share: number;
  segments: Record<Segment, SegmentStat>;
  deciles: { decile: number; lo: number; hi: number; MAPE: number }[];
  histogram: { from: number; to: number; count: number }[];
  scatter: { ref: string; actual: number; pred: number; segment: Segment }[];
}

export interface Option {
  value: string;
  count: number;
}

export interface Options {
  locations: Option[];
  title_kinds: Option[];
  feature_tags: Option[];
  price_range: { min: number; median: number; max: number };
  images_enabled: boolean;
  max_images: number;
  segments: Segment[];
  available_models: string[];
}

export interface ImageHighlights {
  objects: { key: string; percentile: number }[];
  rooms: { key: string; share: number }[];
  quality_index: number | null;
}

export interface TestProperty {
  reference: string;
  location: string;
  title: string;
  kind: string;
  type: string;
  segment: Segment;
  bedrooms: number | null;
  bathrooms: number | null;
  indoor: number | null;
  outdoor: number | null;
  features: string[];
  description: string;
  n_images: number;
  image_highlights: ImageHighlights | null;
  actual?: number;
  prediction?: { price: number; error_pct: number };
  prediction_blind?: { price: number; error_pct: number };
}

export interface PropertyInput {
  location: string;
  title: string;
  bedrooms: number | null;
  bathrooms: number | null;
  indoor: number | null;
  outdoor: number | null;
  features: string[];
  description: string;
}

export interface PredictResult {
  model: string;
  requested_model: string;
  fallback: boolean;
  prediction: { price: number; price_low: number; price_high: number; type: string };
  image_highlights: ImageHighlights | null;
  explain: {
    price: number;
    tags: { tag: string; delta: number; delta_pct: number }[];
    area_curve: { indoor: number; price: number }[];
  };
  used_images: number;
}

export class ApiError extends Error {
  constructor(public status: number, message: string) {
    super(message);
  }
}

async function request<T>(path: string, init?: RequestInit): Promise<T> {
  let res: Response;
  try {
    res = await fetch(path, { ...init, headers: { Accept: "application/json", ...(init?.headers ?? {}) } });
  } catch {
    throw new ApiError(0, "network");
  }
  if (!res.ok) {
    let msg = res.statusText;
    try {
      const body = await res.json();
      msg = typeof body.detail === "string" ? body.detail : JSON.stringify(body.detail);
    } catch {
      /* ne JSON */
    }
    throw new ApiError(res.status, msg);
  }
  return res.json() as Promise<T>;
}

export const api = {
  health: () => request<{ status: string }>("/api/health"),
  models: () => request<ModelsResponse>("/api/models"),
  stats: () => request<LiveStats>("/api/stats"),
  options: () => request<Options>("/api/options"),
  round: (segment?: Segment | null) =>
    request<TestProperty>(`/api/challenge/round${segment ? `?segment=${segment}` : ""}`),
  reveal: (ref: string) => request<TestProperty>(`/api/test-properties/${encodeURIComponent(ref)}?reveal=true`),
  predict: (body: PropertyInput, images: File[] = [], signal?: AbortSignal, model = "nn_main") => {
    const q = `?model=${encodeURIComponent(model)}`;
    if (!images.length) {
      return request<PredictResult>(`/api/predict${q}`, {
        method: "POST",
        body: JSON.stringify(body),
        headers: { "Content-Type": "application/json" },
        signal,
      });
    }
    const fd = new FormData();
    fd.append("data", JSON.stringify(body));
    images.forEach((f) => fd.append("images", f, f.name));
    return request<PredictResult>(`/api/predict/images${q}`, { method: "POST", body: fd, signal });
  },
};
