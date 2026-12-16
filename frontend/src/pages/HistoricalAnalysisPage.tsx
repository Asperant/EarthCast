import { useState } from "react";
import { useMutation } from "@tanstack/react-query";
import { Play } from "lucide-react";
import { api } from "../api/client";
import type { ForecastResponse } from "../types/api";
import { EChartBox } from "../charts/EChartBox";
import { ChartContainer, ErrorState, MetricCard } from "../components/UiPrimitives";

export function HistoricalAnalysisPage() {
  const [startDate, setStartDate] = useState("2024-01-10");
  const [count, setCount] = useState(8);
  const [stepHours, setStepHours] = useState(12);
  const [results, setResults] = useState<ForecastResponse[]>([]);

  const evalMut = useMutation({
    mutationFn: async () => {
      const startMs = Date.parse(`${startDate}T00:00:00Z`);
      const out: ForecastResponse[] = [];
      for (let i = 0; i < count; i++) {
        const ts = new Date(startMs + i * stepHours * 3600 * 1000).toISOString();
        out.push(await api.runReplayForecast(ts, true));
      }
      return out;
    },
    onSuccess: (data) => setResults(data),
  });

  const evaluated = results.filter(
    (r) => r.actual_observation?.actual_temperature_24h_celsius != null,
  );
  const n = evaluated.length;
  const tempErrors = evaluated.map(
    (r) => r.temperature.prediction_celsius - (r.actual_observation!.actual_temperature_24h_celsius as number),
  );
  const mae = n > 0 ? tempErrors.reduce((a, b) => a + Math.abs(b), 0) / n : null;
  const rmse = n > 0 ? Math.sqrt(tempErrors.reduce((a, b) => a + b * b, 0) / n) : null;
  const mbe = n > 0 ? tempErrors.reduce((a, b) => a + b, 0) / n : null;

  const posCount = evaluated.filter((r) => Boolean(r.actual_observation?.actual_rain_24h)).length;
  const negCount = n - posCount;
  const brier =
    n > 0
      ? evaluated.reduce(
          (a, r) => a + (r.precipitation.probability - Number(r.actual_observation!.actual_rain_24h ?? 0)) ** 2,
          0,
        ) / n
      : null;

  const chartOption = {
    backgroundColor: "transparent",
    tooltip: { trigger: "axis" },
    legend: { data: ["Predicted Temp (C)", "Actual Temp (C)", "Rain Prob (%)"], textStyle: { color: "#94a3b8" }, bottom: 0 },
    grid: { left: 48, right: 48, top: 24, bottom: 48 },
    xAxis: {
      type: "category",
      data: results.map((r) => r.temperature_valid_at_utc.slice(0, 16)),
      axisLabel: { color: "#94a3b8", fontSize: 10 },
    },
    yAxis: [
      { type: "value", name: "Temp (C)", axisLabel: { color: "#f59e0b" }, splitLine: { lineStyle: { color: "rgba(148,163,184,0.12)" } } },
      { type: "value", name: "Prob (%)", min: 0, max: 100, axisLabel: { color: "#06b6d4" }, splitLine: { show: false } },
    ],
    series: [
      { name: "Predicted Temp (C)", type: "line", yAxisIndex: 0, data: results.map((r) => Number(r.temperature.prediction_celsius.toFixed(2))), itemStyle: { color: "#f59e0b" } },
      { name: "Actual Temp (C)", type: "line", yAxisIndex: 0, data: results.map((r) => r.actual_observation?.actual_temperature_24h_celsius ?? null), itemStyle: { color: "#10b981" } },
      { name: "Rain Prob (%)", type: "bar", yAxisIndex: 1, data: results.map((r) => Number((r.precipitation.probability * 100).toFixed(1))), itemStyle: { color: "rgba(6,182,212,0.45)" } },
    ],
  };

  return (
    <div className="space-y-6">
      <ChartContainer
        title="Bounded 2023–2024 Historical Evaluation"
        subtitle="Runs real causal replay inference over permitted 2023–2024 origins (x-axis: target validity timestamp)"
      >
        <div className="grid grid-cols-1 gap-3 sm:grid-cols-4">
          <div>
            <label className="block text-xs text-slate-400">Start Date (2023–2024)</label>
            <input
              type="date"
              min="2023-01-01"
              max="2024-12-20"
              value={startDate}
              onChange={(e) => setStartDate(e.target.value)}
              className="mt-1 w-full rounded-lg border border-slate-700 bg-slate-950 px-3 py-2 text-sm [.light_&]:bg-white"
            />
          </div>
          <div>
            <label className="block text-xs text-slate-400">Sample Count (1–24)</label>
            <input
              type="number"
              min={1}
              max={24}
              value={count}
              onChange={(e) => setCount(Math.min(24, Math.max(1, Number(e.target.value))))}
              className="mt-1 w-full rounded-lg border border-slate-700 bg-slate-950 px-3 py-2 text-sm [.light_&]:bg-white"
            />
          </div>
          <div>
            <label className="block text-xs text-slate-400">Step (Hours)</label>
            <select
              value={stepHours}
              onChange={(e) => setStepHours(Number(e.target.value))}
              className="mt-1 w-full rounded-lg border border-slate-700 bg-slate-950 px-3 py-2 text-sm [.light_&]:bg-white"
            >
              <option value={6}>6 hours</option>
              <option value={12}>12 hours</option>
              <option value={24}>24 hours</option>
            </select>
          </div>
          <div className="flex items-end">
            <button
              type="button"
              disabled={evalMut.isPending}
              onClick={() => evalMut.mutate()}
              className="inline-flex w-full items-center justify-center gap-2 rounded-lg bg-cyan-500 px-4 py-2 text-sm font-semibold text-slate-950 hover:bg-cyan-400 disabled:opacity-50"
            >
              <Play className="h-4 w-4" />
              {evalMut.isPending ? "Evaluating..." : "Evaluate Range"}
            </button>
          </div>
        </div>
        {evalMut.isError && <div className="mt-3"><ErrorState message={(evalMut.error as Error).message} /></div>}
      </ChartContainer>

      {results.length > 0 && (
        <>
          <div className="grid grid-cols-1 gap-4 sm:grid-cols-4">
            <MetricCard label="Evaluated / Total" value={`${n} / ${results.length}`} sublabel={`Rain pos: ${posCount} • neg: ${negCount}`} />
            <MetricCard label="Temp MAE" value={mae != null ? `${mae.toFixed(3)} °C` : "Undefined"} sublabel={mbe != null ? `MBE: ${mbe.toFixed(3)} °C` : undefined} accent="amber" />
            <MetricCard label="Temp RMSE" value={rmse != null ? `${rmse.toFixed(3)} °C` : "Undefined"} accent="amber" />
            <MetricCard
              label="Rain Brier Score"
              value={brier != null ? brier.toFixed(4) : "Undefined"}
              sublabel={posCount === 0 || negCount === 0 ? "AP/ROC-AUC undefined (single-class)" : "Both classes observed"}
              accent="cyan"
            />
          </div>

          <ChartContainer title="Predicted vs Actual Trajectory" subtitle="Target validity timestamp on x-axis">
            <EChartBox option={chartOption} height={340} />
          </ChartContainer>
        </>
      )}
    </div>
  );
}
