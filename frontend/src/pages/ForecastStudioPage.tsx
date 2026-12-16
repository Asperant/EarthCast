import { useState, type FormEvent } from "react";
import { useMutation } from "@tanstack/react-query";
import { CheckCircle2, CloudRain, Play, Thermometer, Upload } from "lucide-react";
import { api } from "../api/client";
import type { ForecastResponse } from "../types/api";
import {
  ChartContainer,
  ErrorState,
  MetricCard,
  ScientificLimitationNotice,
  StatusBadge,
} from "../components/UiPrimitives";

export function ForecastStudioPage() {
  const [mode, setMode] = useState<"replay" | "supplied">("replay");
  const [dateStr, setDateStr] = useState("2024-01-15");
  const [hourStr, setHourStr] = useState("12");
  const [clientError, setClientError] = useState<string | null>(null);
  const [jsonText, setJsonText] = useState("");
  const [lastResult, setLastResult] = useState<ForecastResponse | null>(null);

  const replayMut = useMutation({
    mutationFn: (originIso: string) => api.runReplayForecast(originIso, true),
    onSuccess: (data) => setLastResult(data),
  });

  const suppliedMut = useMutation({
    mutationFn: (payload: unknown) => api.runSuppliedForecast(payload),
    onSuccess: (data) => setLastResult(data),
  });

  const isPending = replayMut.isPending || suppliedMut.isPending;

  const handleSubmit = (e: FormEvent) => {
    e.preventDefault();
    if (isPending) return;
    setClientError(null);

    if (mode === "replay") {
      if (!/^\d{4}-\d{2}-\d{2}$/.test(dateStr)) {
        setClientError("Please select a valid YYYY-MM-DD date.");
        return;
      }
      const year = Number(dateStr.slice(0, 4));
      if (year < 2023 || year > 2024) {
        setClientError("Permitted historical replay range is strictly 2023-01-01 through 2024-12-31 (2025 holdout is excluded).");
        return;
      }
      const hh = hourStr.padStart(2, "0");
      replayMut.mutate(`${dateStr}T${hh}:00:00Z`);
    } else {
      try {
        const parsed = JSON.parse(jsonText);
        if (!parsed || typeof parsed !== "object" || !Array.isArray(parsed.legacy_observations)) {
          setClientError("Supplied JSON must include forecast_origin_utc, location, legacy_observations (≥169h), regional_timestamps_utc (≥12h), and regional_weather.");
          return;
        }
        suppliedMut.mutate(parsed);
      } catch {
        setClientError("Invalid JSON syntax in supplied observations payload.");
      }
    }
  };

  const handleFileUpload = async (file: File | undefined) => {
    if (!file) return;
    if (file.size > 10 * 1024 * 1024) {
      setClientError("Uploaded JSON exceeds 10 MB request limit.");
      return;
    }
    const txt = await file.text();
    setJsonText(txt);
    setClientError(null);
  };

  const apiErr = (replayMut.error || suppliedMut.error) as Error | null;

  return (
    <div className="space-y-6">
      <ScientificLimitationNotice />

      <div className="grid grid-cols-1 gap-6 lg:grid-cols-3">
        <ChartContainer
          title="Forecast Request Controls"
          subtitle="Permitted historical replay (2023–2024 UTC) or validated supplied JSON"
        >
          <form noValidate onSubmit={handleSubmit} className="space-y-4">
            <div className="flex rounded-lg border border-slate-700/80 p-1 text-xs">
              <button
                type="button"
                onClick={() => setMode("replay")}
                className={`flex-1 rounded-md py-1.5 font-medium transition-colors ${
                  mode === "replay"
                    ? "bg-cyan-500/20 text-cyan-300 [.light_&]:text-cyan-700"
                    : "text-slate-400 hover:text-slate-200"
                }`}
              >
                Historical Replay
              </button>
              <button
                type="button"
                onClick={() => setMode("supplied")}
                className={`flex-1 rounded-md py-1.5 font-medium transition-colors ${
                  mode === "supplied"
                    ? "bg-cyan-500/20 text-cyan-300 [.light_&]:text-cyan-700"
                    : "text-slate-400 hover:text-slate-200"
                }`}
              >
                Supplied JSON
              </button>
            </div>

            {mode === "replay" ? (
              <div className="space-y-3">
                <div>
                  <label htmlFor="replay-date" className="block text-xs font-medium text-slate-300 [.light_&]:text-slate-700">
                    Forecast Origin Date (UTC, 2023–2024)
                  </label>
                  <input
                    id="replay-date"
                    type="date"
                    min="2023-01-01"
                    max="2024-12-31"
                    value={dateStr}
                    onChange={(e) => setDateStr(e.target.value)}
                    className="mt-1 w-full rounded-lg border border-slate-700 bg-slate-950 px-3 py-2 text-sm text-slate-100 [.light_&]:bg-white [.light_&]:text-slate-900 [.light_&]:border-slate-300"
                  />
                </div>
                <div>
                  <label htmlFor="replay-hour" className="block text-xs font-medium text-slate-300 [.light_&]:text-slate-700">
                    Hour (UTC)
                  </label>
                  <select
                    id="replay-hour"
                    value={hourStr}
                    onChange={(e) => setHourStr(e.target.value)}
                    className="mt-1 w-full rounded-lg border border-slate-700 bg-slate-950 px-3 py-2 text-sm text-slate-100 [.light_&]:bg-white [.light_&]:text-slate-900 [.light_&]:border-slate-300"
                  >
                    {Array.from({ length: 24 }).map((_, h) => (
                      <option key={h} value={String(h)}>
                        {String(h).padStart(2, "0")}:00 UTC
                      </option>
                    ))}
                  </select>
                </div>
              </div>
            ) : (
              <div className="space-y-3">
                <label className="flex cursor-pointer items-center justify-center gap-2 rounded-lg border border-dashed border-slate-700 p-3 text-xs text-slate-300 hover:border-cyan-500/50">
                  <Upload className="h-4 w-4 text-cyan-400" />
                  <span>Upload Validated Observation JSON</span>
                  <input
                    type="file"
                    accept="application/json,.json"
                    className="hidden"
                    onChange={(e) => handleFileUpload(e.target.files?.[0])}
                  />
                </label>
                <textarea
                  rows={5}
                  value={jsonText}
                  onChange={(e) => setJsonText(e.target.value)}
                  placeholder='{"forecast_origin_utc": "2024-06-15T12:00:00Z", ...}'
                  className="w-full rounded-lg border border-slate-700 bg-slate-950 p-2.5 font-mono text-xs text-slate-200 [.light_&]:bg-white [.light_&]:text-slate-900"
                />
              </div>
            )}

            {(clientError || apiErr) && (
              <ErrorState
                message={clientError ?? apiErr?.message ?? "Forecast failed"}
                onRetry={() => handleSubmit({ preventDefault: () => {} } as FormEvent)}
              />
            )}

            <button
              type="submit"
              disabled={isPending}
              className="flex w-full items-center justify-center gap-2 rounded-lg bg-cyan-500 px-4 py-2.5 text-sm font-semibold text-slate-950 transition hover:bg-cyan-400 disabled:opacity-50"
            >
              <Play className="h-4 w-4" />
              {isPending ? "Running Production Inference..." : "Run Forecast"}
            </button>
          </form>
        </ChartContainer>

        <div className="lg:col-span-2 space-y-4">
          {!lastResult ? (
            <ChartContainer title="Forecast Output" subtitle="Select a permitted UTC origin and click Run Forecast">
              <div className="py-12 text-center text-sm text-slate-400">
                No forecast executed yet in this session.
              </div>
            </ChartContainer>
          ) : (
            <div className="space-y-4">
              <div className="flex flex-wrap items-center justify-between gap-2 rounded-xl border border-emerald-500/30 bg-emerald-500/10 px-4 py-2.5 text-xs text-emerald-200 [.light_&]:text-emerald-800">
                <div className="flex items-center gap-2">
                  <CheckCircle2 className="h-4 w-4 text-emerald-400" />
                  <span>
                    Forecast generated for <strong>{lastResult.forecast_origin_utc}</strong> ({lastResult.processing_ms.toFixed(1)} ms)
                  </span>
                </div>
                <StatusBadge status="info" label={lastResult.data_source.source_provenance} />
              </div>

              <div className="grid grid-cols-1 gap-4 sm:grid-cols-2">
                <MetricCard
                  label="Predicted Temperature (t+24h)"
                  value={
                    <span className="inline-flex items-center gap-2 text-amber-400 [.light_&]:text-amber-600">
                      <Thermometer className="h-5 w-5" />
                      {lastResult.temperature.prediction_celsius.toFixed(2)} °C
                    </span>
                  }
                  sublabel={`Valid: ${lastResult.temperature_valid_at_utc} • ${lastResult.temperature.model_id}`}
                  accent="amber"
                />
                <MetricCard
                  label="Rain Probability (t+1h..t+24h ≥ 1.0 mm)"
                  value={
                    <span className="inline-flex items-center gap-2 text-cyan-400 [.light_&]:text-cyan-600">
                      <CloudRain className="h-5 w-5" />
                      {(lastResult.precipitation.probability * 100).toFixed(1)}%
                    </span>
                  }
                  sublabel={`Threshold ${lastResult.precipitation.threshold.toFixed(2)} • ${lastResult.precipitation.model_id}`}
                  accent="cyan"
                  badge={
                    <StatusBadge
                      status={lastResult.precipitation.predicted_rain ? "info" : "neutral"}
                      label={lastResult.precipitation.predicted_rain ? "RAIN" : "NO RAIN"}
                    />
                  }
                />
              </div>

              {lastResult.actual_observation && (
                <ChartContainer
                  title="Actual Historical Observation (2023–2024 Verification)"
                  subtitle={`Source: ${lastResult.actual_observation.observation_source} • Valid at: ${lastResult.actual_observation.target_valid_at_utc}`}
                >
                  {lastResult.actual_observation.actual_temperature_24h_celsius != null ? (
                    <div className="grid grid-cols-1 gap-4 sm:grid-cols-3 text-xs">
                      <div className="rounded-lg bg-slate-950/60 p-3 [.light_&]:bg-slate-100">
                        <div className="text-slate-400">Actual Temp (t+24h)</div>
                        <div className="mt-1 text-base font-semibold">
                          {lastResult.actual_observation.actual_temperature_24h_celsius.toFixed(2)} °C
                        </div>
                        <div className="mt-1 text-slate-400">
                          Signed Err:{" "}
                          {(
                            lastResult.temperature.prediction_celsius -
                            lastResult.actual_observation.actual_temperature_24h_celsius
                          ).toFixed(2)}{" "}
                          °C
                        </div>
                      </div>
                      <div className="rounded-lg bg-slate-950/60 p-3 [.light_&]:bg-slate-100">
                        <div className="text-slate-400">Absolute Temp Error</div>
                        <div className="mt-1 text-base font-semibold">
                          {Math.abs(
                            lastResult.temperature.prediction_celsius -
                              lastResult.actual_observation.actual_temperature_24h_celsius,
                          ).toFixed(2)}{" "}
                          °C
                        </div>
                      </div>
                      <div className="rounded-lg bg-slate-950/60 p-3 [.light_&]:bg-slate-100">
                        <div className="text-slate-400">Actual Rain Outcome</div>
                        <div className="mt-1 text-base font-semibold">
                          {Boolean(lastResult.actual_observation.actual_rain_24h) ? "RAIN (≥1.0 mm)" : "NO RAIN (<1.0 mm)"}
                        </div>
                        <div className="mt-1 text-slate-400">
                          Accumulation:{" "}
                          {lastResult.actual_observation.actual_precipitation_sum_24h_mm?.toFixed(2) ?? "—"} mm
                        </div>
                      </div>
                    </div>
                  ) : (
                    <div className="text-xs text-amber-300 [.light_&]:text-amber-700">
                      Actual observation unavailable:{" "}
                      <code>{lastResult.actual_observation.unavailable_reason ?? "boundary_excluded"}</code>
                    </div>
                  )}
                </ChartContainer>
              )}
            </div>
          )}
        </div>
      </div>
    </div>
  );
}
