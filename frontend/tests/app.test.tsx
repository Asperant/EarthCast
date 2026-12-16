import { describe, expect, it, vi, beforeEach } from "vitest";
import { render, screen, fireEvent } from "@testing-library/react";
import { App } from "../src/app/App";
import { ForecastResponseSchema } from "../src/types/api";

describe("EarthCast Frontend Unit & Component Tests", () => {
  beforeEach(() => {
    vi.stubGlobal(
      "fetch",
      vi.fn(async (url: string) => {
        if (url.includes("/health/ready")) {
          return new Response(
            JSON.stringify({
              ready: true,
              model_release: "earthcast-v1.0.0",
              temperature_ready: true,
              precipitation_ready: true,
              preprocessing_ready: true,
              replay_ready: true,
              details: {},
            }),
            { status: 200 },
          );
        }
        if (url.includes("/api/v1/models")) {
          return new Response(
            JSON.stringify({
              model_release: "earthcast-v1.0.0",
              temperature: {
                model_id: "reg_t12_flat_140f_mlp",
                architecture_family: "MLP",
                parameter_count: 81665,
                input_representation: "flat_regional_plus_140f",
                required_history_hours: 169,
                output_semantics: "Temperature at t+24h (C)",
                artifact_sha256: "abc",
              },
              precipitation: {
                model_id: "cls_st_equal_probability_ensemble",
                architecture_family: "Ensemble",
                ensemble_members: ["cls_t15_cnngru", "cls_t15_cnntrans", "cls_t15_factorized", "cls_t15_hybrid_cnngru_140f"],
                ensemble_weights: { cls_t15_cnngru: 0.25 },
                ensemble_space: "prob",
                frozen_threshold_2023: 0.4,
                required_history_hours: 169,
                output_semantics: "P(rain >= 1.0mm)",
                artifact_sha256: "def",
              },
            }),
            { status: 200 },
          );
        }
        if (url.includes("/api/v1/monitoring/summary")) {
          return new Response(
            JSON.stringify({
              monitoring_enabled: true,
              db_path: "runtime/monitoring/earthcast.sqlite3",
              db_size_bytes: 1024,
              baselines_id: "training_baselines_2015_2022_v1",
              total_predictions: 148,
              evaluated_count: 144,
              pending_count: 4,
              unavailable_count: 0,
              invalid_count: 0,
              active_alerts: { CRITICAL: 0, WARNING: 0, INFO: 0, total: 0 },
              latest_window: null,
              latest_performance: null,
              latest_replay_run: null,
            }),
            { status: 200 },
          );
        }
        return new Response(JSON.stringify({}), { status: 200 });
      }),
    );
  });

  it("renders AppShell navigation groups and scientific limitation notice", async () => {
    render(<App />);
    expect(screen.getByText("FORECASTING")).toBeInTheDocument();
    expect(screen.getByText("MACHINE LEARNING")).toBeInTheDocument();
    expect(screen.getByText("PLATFORM")).toBeInTheDocument();
    expect(screen.getByRole("note", { name: /Scientific Scope/i })).toBeInTheDocument();
  });

  it("rejects 2025 forecast date in Forecast Studio client validation", async () => {
    window.history.pushState({}, "", "/forecast");
    render(<App />);
    const dateInput = screen.getByLabelText(/Forecast Origin Date/i) as HTMLInputElement;
    fireEvent.change(dateInput, { target: { value: "2025-06-15" } });
    fireEvent.click(screen.getByRole("button", { name: /Run Forecast/i }));
    expect(await screen.findByText(/2025 holdout is excluded/i)).toBeInTheDocument();
  });

  it("validates ForecastResponseSchema strictly with Zod", () => {
    const valid = {
      request_id: "r1",
      model_release: "earthcast-v1.0.0",
      forecast_origin_utc: "2024-01-15T12:00:00+00:00",
      temperature_valid_at_utc: "2024-01-16T12:00:00+00:00",
      forecast_horizon_hours: 24,
      location: { name: "Antalya", latitude: 37.0, longitude: 30.75 },
      temperature: { model_id: "reg_t12_flat_140f_mlp", prediction_celsius: 14.5, unit: "C" },
      precipitation: {
        model_id: "cls_st_equal_probability_ensemble",
        probability: 0.55,
        threshold: 0.4,
        predicted_rain: true,
        accumulation_threshold_mm: 1.0,
        interval_start_utc: "2024-01-15T13:00:00+00:00",
        interval_end_utc: "2024-01-16T12:00:00+00:00",
      },
      data_source: {
        provider: "open_meteo_era5_local_replay",
        dataset_type: "retrospective_era5_2023_2024",
        source_provenance: "verified_historical_replay",
        latest_observation_utc: "2024-01-15T12:00:00+00:00",
      },
      mode: "historical_replay",
      operational_status: "retrospective_model",
      warnings: [],
      processing_ms: 42.1,
    };
    expect(() => ForecastResponseSchema.parse(valid)).not.toThrow();
    expect(() => ForecastResponseSchema.parse({ ...valid, operational_status: "live" })).toThrow();
  });

  it("renders four-member ensemble in Model Registry", async () => {
    window.history.pushState({}, "", "/models");
    render(<App />);
    expect(await screen.findByText("cls_t15_cnngru")).toBeInTheDocument();
    expect(screen.getByText("cls_t15_cnntrans")).toBeInTheDocument();
    expect(screen.getByText("cls_t15_factorized")).toBeInTheDocument();
    expect(screen.getByText("cls_t15_hybrid_cnngru_140f")).toBeInTheDocument();
  });
});
