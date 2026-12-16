import { z } from "zod";

export const ForecastResponseSchema = z.object({
  request_id: z.string(),
  model_release: z.string(),
  forecast_origin_utc: z.string(),
  temperature_valid_at_utc: z.string(),
  forecast_horizon_hours: z.number(),
  location: z.object({
    name: z.string(),
    latitude: z.number(),
    longitude: z.number(),
  }),
  temperature: z.object({
    model_id: z.string(),
    prediction_celsius: z.number(),
    unit: z.string().default("C"),
  }),
  precipitation: z.object({
    model_id: z.string(),
    probability: z.number(),
    threshold: z.number(),
    predicted_rain: z.boolean(),
    accumulation_threshold_mm: z.number(),
    interval_start_utc: z.string(),
    interval_end_utc: z.string(),
  }),
  data_source: z.object({
    provider: z.string(),
    dataset_type: z.string(),
    source_provenance: z.enum(["verified_historical_replay", "user_supplied_unverified_source"]),
    latest_observation_utc: z.string(),
  }),
  mode: z.enum(["historical_replay", "supplied_observations"]),
  operational_status: z.literal("retrospective_model"),
  monitoring_status: z.enum(["recorded", "degraded", "not_recorded"]).optional(),
  warnings: z.array(z.string()).default([]),
  processing_ms: z.number(),
  actual_observation: z
    .object({
      actual_temperature_24h_celsius: z.number().nullable(),
      actual_precipitation_sum_24h_mm: z.number().nullable(),
      actual_rain_24h: z.union([z.boolean(), z.number()]).nullable(),
      observation_source: z.string(),
      target_valid_at_utc: z.string(),
      unavailable_reason: z.string().nullable().optional(),
    })
    .nullable()
    .optional(),
});

export type ForecastResponse = z.infer<typeof ForecastResponseSchema>;

export interface ReadyResponse {
  ready: boolean;
  model_release: string;
  temperature_ready: boolean;
  precipitation_ready: boolean;
  preprocessing_ready: boolean;
  replay_ready: boolean;
  details: Record<string, unknown>;
}

export interface ModelsResponse {
  model_release: string;
  temperature: {
    model_id: string;
    architecture_family: string;
    parameter_count: number;
    input_representation: string;
    required_history_hours: number;
    output_semantics: string;
    artifact_sha256: string;
  };
  precipitation: {
    model_id: string;
    architecture_family: string;
    ensemble_members: string[];
    ensemble_weights: Record<string, number>;
    ensemble_space: string;
    frozen_threshold_2023: number;
    required_history_hours: number;
    output_semantics: string;
    artifact_sha256: string;
  };
}

export interface MonitoringSummary {
  monitoring_enabled: boolean;
  db_path: string;
  db_size_bytes: number;
  baselines_id: string | null;
  total_predictions: number;
  evaluated_count: number;
  pending_count: number;
  unavailable_count: number;
  invalid_count: number;
  active_alerts: {
    CRITICAL: number;
    WARNING: number;
    INFO: number;
    total: number;
  };
  latest_window: Record<string, unknown> | null;
  latest_performance: {
    window_id: number;
    evaluated_count: number;
    positive_count: number;
    negative_count: number;
    temp_mae: number | null;
    temp_rmse: number | null;
    temp_mbe: number | null;
    temp_r2: number | null;
    rain_ap: number | null;
    rain_roc_auc: number | null;
    rain_f1: number | null;
    rain_brier: number | null;
    undefined_reasons: Record<string, string>;
  } | null;
  latest_replay_run: Record<string, unknown> | null;
}

export interface RegionalChannel {
  id: string;
  label: string;
  unit: string;
  derived: boolean;
}

export interface RegionalSnapshotResponse {
  timestamp_utc: string;
  channel: RegionalChannel;
  latitudes_n_to_s: number[];
  longitudes_w_to_e: number[];
  center_cell: { row: number; col: number; latitude: number; longitude: number; value: number };
  min_value: number;
  max_value: number;
  grid: number[][];
  field_notice: string;
}

export interface RegionalHistoryResponse {
  end_timestamp_utc: string;
  hours: number;
  channel: RegionalChannel;
  latitudes_n_to_s: number[];
  longitudes_w_to_e: number[];
  center_cell: { row: number; col: number; latitude: number; longitude: number };
  global_min: number;
  global_max: number;
  frames: Array<{
    timestamp_utc: string;
    center_value: number;
    grid: number[][];
  }>;
  field_notice: string;
}
