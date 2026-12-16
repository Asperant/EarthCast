import { useQuery } from "@tanstack/react-query";
import { Link } from "react-router-dom";
import { ArrowRight, CloudRain, Thermometer } from "lucide-react";
import { api } from "../api/client";
import { EChartBox } from "../charts/EChartBox";
import {
  ChartContainer,
  ErrorState,
  LoadingSkeleton,
  MetricCard,
  ScientificLimitationNotice,
  StatusBadge,
} from "../components/UiPrimitives";

export function OverviewPage() {
  const readyQ = useQuery({ queryKey: ["health-ready"], queryFn: api.getReady });
  const modelsQ = useQuery({ queryKey: ["models"], queryFn: api.getModels });
  const monQ = useQuery({ queryKey: ["monitoring-summary"], queryFn: api.getMonitoringSummary });
  const sampleFcQ = useQuery({
    queryKey: ["overview-sample-forecast"],
    queryFn: () => api.runReplayForecast("2024-01-15T12:00:00Z", true),
  });

  const perfHistoryOption = {
    backgroundColor: "transparent",
    tooltip: { trigger: "axis" },
    legend: {
      data: ["Temperature RMSE (C)", "Precipitation AP"],
      textStyle: { color: "#94a3b8" },
      bottom: 0,
    },
    grid: { left: 48, right: 48, top: 24, bottom: 48 },
    xAxis: {
      type: "category",
      data: ["2023 (Development)", "2024 (Internal Comparison)", "2025 (Holdout, Audited)"],
      axisLabel: { color: "#94a3b8", fontSize: 11 },
    },
    yAxis: [
      {
        type: "value",
        name: "RMSE (C)",
        min: 1.4,
        max: 1.8,
        axisLabel: { color: "#f59e0b" },
        splitLine: { lineStyle: { color: "rgba(148,163,184,0.12)" } },
      },
      {
        type: "value",
        name: "AP",
        min: 0.8,
        max: 0.95,
        axisLabel: { color: "#06b6d4" },
        splitLine: { show: false },
      },
    ],
    series: [
      {
        name: "Temperature RMSE (C)",
        type: "bar",
        yAxisIndex: 0,
        data: [1.5826, 1.674, 1.6236],
        itemStyle: { color: "#f59e0b", borderRadius: [6, 6, 0, 0] },
      },
      {
        name: "Precipitation AP",
        type: "line",
        yAxisIndex: 1,
        data: [0.8886, 0.8715, 0.9104],
        symbolSize: 8,
        itemStyle: { color: "#06b6d4" },
        lineStyle: { width: 3 },
      },
    ],
  };

  return (
    <div className="space-y-6">
      <ScientificLimitationNotice />

      <div className="grid grid-cols-1 gap-4 sm:grid-cols-2 lg:grid-cols-4">
        <MetricCard
          label="Active Release"
          value={modelsQ.data?.model_release ?? "earthcast-v1.0.0"}
          sublabel="Antalya 37.00°N, 30.75°E • 24h Horizon"
          accent="slate"
          badge={
            readyQ.data?.ready ? (
              <StatusBadge status="ok" label="Ready" />
            ) : (
              <StatusBadge status="neutral" label="Checking" />
            )
          }
        />
        <MetricCard
          label="Temperature Holdout RMSE"
          value="1.6236 °C"
          sublabel="reg_t12_flat_140f_mlp • 2025 Holdout (Audited)"
          accent="amber"
        />
        <MetricCard
          label="Precipitation Holdout AP"
          value="0.9104"
          sublabel="cls_st_equal_probability_ensemble • Thr 0.40"
          accent="cyan"
        />
        <MetricCard
          label="Monitoring Records"
          value={monQ.data ? monQ.data.total_predictions.toLocaleString() : "—"}
          sublabel={
            monQ.data
              ? `${monQ.data.evaluated_count} evaluated • ${monQ.data.active_alerts.total} active alerts`
              : "Loading SQLite store..."
          }
          accent="emerald"
        />
      </div>

      <div className="grid grid-cols-1 gap-6 lg:grid-cols-5">
        <div className="lg:col-span-2 space-y-4">
          <ChartContainer
            title="Live Sample Historical Forecast"
            subtitle="Origin: 2024-01-15T12:00:00Z (Real Production Inference)"
            actions={
              <Link
                to="/forecast"
                className="inline-flex items-center gap-1 rounded-lg bg-cyan-500/20 px-3 py-1.5 text-xs font-medium text-cyan-300 hover:bg-cyan-500/30 [.light_&]:text-cyan-700"
              >
                Forecast Studio <ArrowRight className="h-3.5 w-3.5" />
              </Link>
            }
          >
            {sampleFcQ.isLoading && <LoadingSkeleton lines={4} />}
            {sampleFcQ.isError && (
              <ErrorState
                message={(sampleFcQ.error as Error).message}
                onRetry={() => sampleFcQ.refetch()}
              />
            )}
            {sampleFcQ.data && (
              <div className="space-y-3">
                <div className="grid grid-cols-2 gap-3">
                  <div className="rounded-lg border border-amber-500/30 bg-amber-500/10 p-3">
                    <div className="flex items-center gap-1.5 text-xs text-amber-300 [.light_&]:text-amber-700">
                      <Thermometer className="h-3.5 w-3.5" /> Temp (t+24h)
                    </div>
                    <div className="mt-1 text-xl font-bold">
                      {sampleFcQ.data.temperature.prediction_celsius.toFixed(2)} °C
                    </div>
                    {sampleFcQ.data.actual_observation?.actual_temperature_24h_celsius != null && (
                      <div className="mt-0.5 text-[11px] text-slate-400">
                        Actual:{" "}
                        {sampleFcQ.data.actual_observation.actual_temperature_24h_celsius.toFixed(2)} °C
                      </div>
                    )}
                  </div>
                  <div className="rounded-lg border border-cyan-500/30 bg-cyan-500/10 p-3">
                    <div className="flex items-center gap-1.5 text-xs text-cyan-300 [.light_&]:text-cyan-700">
                      <CloudRain className="h-3.5 w-3.5" /> Rain Prob
                    </div>
                    <div className="mt-1 text-xl font-bold">
                      {(sampleFcQ.data.precipitation.probability * 100).toFixed(1)}%
                    </div>
                    <div className="mt-0.5 text-[11px] text-slate-400">
                      Decision: {sampleFcQ.data.precipitation.predicted_rain ? "RAIN" : "NO RAIN"} (≥0.40)
                    </div>
                  </div>
                </div>
                <div className="rounded-lg bg-slate-950/60 p-3 text-xs text-slate-400 space-y-1 [.light_&]:bg-slate-100 [.light_&]:text-slate-600">
                  <div>Valid at: {sampleFcQ.data.temperature_valid_at_utc}</div>
                  <div>Source: {sampleFcQ.data.data_source.source_provenance}</div>
                  <div>Latency: {sampleFcQ.data.processing_ms.toFixed(1)} ms</div>
                </div>
              </div>
            )}
          </ChartContainer>
        </div>

        <div className="lg:col-span-3">
          <ChartContainer
            title="Primary Model Performance Across Evaluation Periods"
            subtitle="2023 Development • 2024 Internal Comparison • 2025 Holdout (with documented Task 16 audit caveats; not operational live accuracy)"
          >
            <EChartBox option={perfHistoryOption} height={280} />
          </ChartContainer>
        </div>
      </div>
    </div>
  );
}
