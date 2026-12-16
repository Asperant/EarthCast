import {
  ForecastResponse,
  ForecastResponseSchema,
  ModelsResponse,
  MonitoringSummary,
  ReadyResponse,
  RegionalChannel,
  RegionalHistoryResponse,
  RegionalSnapshotResponse,
} from "../types/api";

export class ApiError extends Error {
  status: number;
  category?: string;

  constructor(message: string, status: number, category?: string) {
    super(message);
    this.status = status;
    this.category = category;
  }
}

async function fetchJson<T>(url: string, init?: RequestInit): Promise<T> {
  const res = await fetch(url, {
    ...init,
    headers: {
      "Content-Type": "application/json",
      Accept: "application/json",
      ...(init?.headers ?? {}),
    },
  });
  if (!res.ok) {
    let msg = `HTTP ${res.status}`;
    let cat: string | undefined;
    try {
      const errBody = await res.json();
      msg = errBody?.message ?? errBody?.detail ?? msg;
      cat = errBody?.error_category;
    } catch {
      // ignore non-JSON body
    }
    throw new ApiError(typeof msg === "string" ? msg : JSON.stringify(msg), res.status, cat);
  }
  return (await res.json()) as T;
}

export const api = {
  getReady: () => fetchJson<ReadyResponse>("/health/ready"),
  getModels: () => fetchJson<ModelsResponse>("/api/v1/models"),
  getPerformance: () => fetchJson<Record<string, unknown>>("/api/v1/models/performance"),
  getMetadata: () => fetchJson<Record<string, unknown>>("/api/v1/metadata"),
  runReplayForecast: async (forecast_origin_utc: string, include_actuals = true): Promise<ForecastResponse> => {
    const raw = await fetchJson<unknown>("/api/v1/replay/forecast", {
      method: "POST",
      body: JSON.stringify({ forecast_origin_utc, include_actuals }),
    });
    return ForecastResponseSchema.parse(raw);
  },
  runSuppliedForecast: async (payload: unknown): Promise<ForecastResponse> => {
    const raw = await fetchJson<unknown>("/api/v1/forecast", {
      method: "POST",
      body: JSON.stringify(payload),
    });
    return ForecastResponseSchema.parse(raw);
  },
  getRegionalChannels: () =>
    fetchJson<{
      grid_shape: [number, number];
      center: { name: string; latitude: number; longitude: number; row: number; col: number };
      latitudes_n_to_s: number[];
      longitudes_w_to_e: number[];
      permitted_range_utc: { start: string; end: string };
      field_notice: string;
      channels: RegionalChannel[];
    }>("/api/v1/regional/channels"),
  getRegionalSnapshot: (timestamp_utc: string, channel: string) =>
    fetchJson<RegionalSnapshotResponse>(
      `/api/v1/regional/snapshot?timestamp_utc=${encodeURIComponent(timestamp_utc)}&channel=${encodeURIComponent(channel)}`,
    ),
  getRegionalHistory: (end_timestamp_utc: string, channel: string, hours = 12) =>
    fetchJson<RegionalHistoryResponse>(
      `/api/v1/regional/history?end_timestamp_utc=${encodeURIComponent(end_timestamp_utc)}&channel=${encodeURIComponent(channel)}&hours=${hours}`,
    ),
  getMonitoringSummary: () => fetchJson<MonitoringSummary>("/api/v1/monitoring/summary"),
  getMonitoringPredictions: (params?: { limit?: number; offset?: number; execution_mode?: string; label_status?: string }) => {
    const qs = new URLSearchParams();
    if (params?.limit) qs.set("limit", String(params.limit));
    if (params?.offset) qs.set("offset", String(params.offset));
    if (params?.execution_mode) qs.set("execution_mode", params.execution_mode);
    if (params?.label_status) qs.set("label_status", params.label_status);
    return fetchJson<{ total: number; limit: number; offset: number; items: Array<Record<string, unknown>> }>(
      `/api/v1/monitoring/predictions?${qs.toString()}`,
    );
  },
  getMonitoringDrift: (limit = 5) =>
    fetchJson<{ count: number; windows: Array<{ window: Record<string, unknown>; features: Array<Record<string, unknown>> }> }>(
      `/api/v1/monitoring/drift?limit=${limit}`,
    ),
  getMonitoringPerformance: (limit = 10) =>
    fetchJson<{ count: number; items: Array<Record<string, unknown>> }>(`/api/v1/monitoring/performance?limit=${limit}`),
  getMonitoringAlerts: (status?: string) =>
    fetchJson<{ count: number; items: Array<Record<string, unknown>> }>(
      `/api/v1/monitoring/alerts${status ? `?status=${encodeURIComponent(status)}` : ""}`,
    ),
  getMonitoringSystem: () => fetchJson<Record<string, unknown>>("/api/v1/monitoring/system"),
  triggerMonitoringReplay: (body: {
    end_origin_utc: string;
    window_hours: 24 | 168 | 720;
    step_hours: number;
    simulated_clock_offset_hours: number;
    baseline_scope?: string | null;
  }) =>
    fetchJson<Record<string, unknown>>("/api/v1/monitoring/replay", {
      method: "POST",
      body: JSON.stringify(body),
    }),
  getResearchSummary: () => fetchJson<Record<string, unknown>>("/api/v1/research/summary"),
  getResearchBenchmark: (task?: string, period?: string) => {
    const qs = new URLSearchParams();
    if (task) qs.set("task", task);
    if (period) qs.set("period", period);
    return fetchJson<{
      candidate_registry_count: number;
      candidates: Array<Record<string, unknown>>;
      unified_2023_2024: Array<Record<string, unknown>>;
      holdout_2025_published: Array<Record<string, unknown>>;
      corrected_skill_2025: Array<Record<string, unknown>>;
    }>(`/api/v1/research/benchmark?${qs.toString()}`);
  },
  getResearchFigures: () =>
    fetchJson<{
      count: number;
      items: Array<{ figure_id: string; filename: string; relative_path: string; category: string; size_bytes: number; url: string }>;
    }>("/api/v1/research/figures"),
};
