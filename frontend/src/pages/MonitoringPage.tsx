import { useState } from "react";
import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import { Play } from "lucide-react";
import { api } from "../api/client";
import { EChartBox } from "../charts/EChartBox";
import { ChartContainer, ErrorState, LoadingSkeleton, MetricCard, StatusBadge } from "../components/UiPrimitives";

export function MonitoringPage() {
  const qc = useQueryClient();
  const [tab, setTab] = useState<"drift" | "performance" | "alerts" | "predictions">("drift");
  const [windowHours, setWindowHours] = useState<24 | 168 | 720>(168);

  const sumQ = useQuery({ queryKey: ["monitoring-summary"], queryFn: api.getMonitoringSummary });
  const driftQ = useQuery({ queryKey: ["monitoring-drift"], queryFn: () => api.getMonitoringDrift(3) });
  const perfQ = useQuery({ queryKey: ["monitoring-performance"], queryFn: () => api.getMonitoringPerformance(10) });
  const alertsQ = useQuery({ queryKey: ["monitoring-alerts"], queryFn: () => api.getMonitoringAlerts() });
  const predsQ = useQuery({ queryKey: ["monitoring-predictions"], queryFn: () => api.getMonitoringPredictions({ limit: 40 }) });

  const replayMut = useMutation({
    mutationFn: () =>
      api.triggerMonitoringReplay({
        end_origin_utc: "2024-02-15T18:00:00Z",
        window_hours: windowHours,
        step_hours: 6,
        simulated_clock_offset_hours: 12,
      }),
    onSuccess: () => {
      qc.invalidateQueries({ queryKey: ["monitoring-summary"] });
      qc.invalidateQueries({ queryKey: ["monitoring-drift"] });
      qc.invalidateQueries({ queryKey: ["monitoring-performance"] });
      qc.invalidateQueries({ queryKey: ["monitoring-alerts"] });
      qc.invalidateQueries({ queryKey: ["monitoring-predictions"] });
    },
  });

  const latestFeatures = driftQ.data?.windows?.[0]?.features ?? [];
  const psiOption = {
    backgroundColor: "transparent",
    tooltip: { trigger: "axis" },
    grid: { left: 48, right: 24, top: 24, bottom: 72 },
    xAxis: {
      type: "category",
      data: latestFeatures.map((f) => String(f.feature_name)),
      axisLabel: { color: "#94a3b8", rotate: 25, fontSize: 10 },
    },
    yAxis: {
      type: "value",
      name: "PSI",
      axisLabel: { color: "#94a3b8" },
      splitLine: { lineStyle: { color: "rgba(148,163,184,0.12)" } },
    },
    series: [
      {
        type: "bar",
        data: latestFeatures.map((f) => (f.psi != null ? Number(Number(f.psi).toFixed(4)) : 0)),
        itemStyle: {
          color: (p: { value: number }) => (p.value >= 0.25 ? "#f43f5e" : p.value >= 0.15 ? "#f59e0b" : "#06b6d4"),
          borderRadius: [4, 4, 0, 0],
        },
      },
    ],
  };

  return (
    <div className="space-y-6">
      <div className="grid grid-cols-1 gap-4 sm:grid-cols-2 lg:grid-cols-4">
        <MetricCard
          label="Total Predictions"
          value={sumQ.data ? sumQ.data.total_predictions.toLocaleString() : "—"}
          sublabel={sumQ.data?.baselines_id ?? "2015–2022 Baselines"}
        />
        <MetricCard
          label="Evaluated / Pending"
          value={sumQ.data ? `${sumQ.data.evaluated_count} / ${sumQ.data.pending_count}` : "—"}
          sublabel={sumQ.data ? `${sumQ.data.unavailable_count} unavailable` : undefined}
          accent="emerald"
        />
        <MetricCard
          label="Latest Window Temp RMSE"
          value={
            sumQ.data?.latest_performance?.temp_rmse != null
              ? `${sumQ.data.latest_performance.temp_rmse.toFixed(3)} °C`
              : "Undefined"
          }
          accent="amber"
        />
        <MetricCard
          label="Active Alerts"
          value={sumQ.data ? sumQ.data.active_alerts.total : "—"}
          sublabel={
            sumQ.data
              ? `${sumQ.data.active_alerts.CRITICAL} CRITICAL • ${sumQ.data.active_alerts.WARNING} WARNING`
              : undefined
          }
          accent={sumQ.data && sumQ.data.active_alerts.CRITICAL > 0 ? "rose" : "cyan"}
        />
      </div>

      <ChartContainer
        title="Historical Monitoring Replay Controls (2023–2024)"
        subtitle="Runs real model inference + delayed-label resolution with simulated clock s = end + 12h"
        actions={
          <div className="flex items-center gap-2">
            <select
              value={windowHours}
              onChange={(e) => setWindowHours(Number(e.target.value) as 24 | 168 | 720)}
              className="rounded-lg border border-slate-700 bg-slate-950 px-2.5 py-1.5 text-xs [.light_&]:bg-white"
            >
              <option value={24}>24h Window</option>
              <option value={168}>168h (7d) Window</option>
              <option value={720}>720h (30d) Window</option>
            </select>
            <button
              type="button"
              disabled={replayMut.isPending}
              onClick={() => replayMut.mutate()}
              className="inline-flex items-center gap-1.5 rounded-lg bg-cyan-500 px-3 py-1.5 text-xs font-semibold text-slate-950 hover:bg-cyan-400 disabled:opacity-50"
            >
              <Play className="h-3.5 w-3.5" />
              {replayMut.isPending ? "Running Replay..." : "Run Replay Simulation"}
            </button>
          </div>
        }
      >
        {replayMut.isError && <ErrorState message={(replayMut.error as Error).message} />}
        <div className="flex flex-wrap gap-2 border-b border-slate-800 pb-3 text-xs [.light_&]:border-slate-200">
          {(["drift", "performance", "alerts", "predictions"] as const).map((t) => (
            <button
              key={t}
              type="button"
              onClick={() => setTab(t)}
              className={`rounded-lg px-3 py-1.5 font-medium capitalize ${
                tab === t ? "bg-cyan-500/20 text-cyan-300 [.light_&]:text-cyan-700" : "text-slate-400 hover:text-slate-200"
              }`}
            >
              {t}
            </button>
          ))}
        </div>

        <div className="mt-4">
          {tab === "drift" && (
            <div className="space-y-4">
              {driftQ.isLoading && <LoadingSkeleton lines={4} />}
              {latestFeatures.length > 0 && <EChartBox option={psiOption} height={280} />}
              <div className="overflow-x-auto">
                <table className="w-full text-left text-xs">
                  <thead className="border-b border-slate-800 text-slate-400 [.light_&]:border-slate-200">
                    <tr>
                      <th className="py-2 pr-3">Feature</th>
                      <th className="py-2 pr-3">Kind</th>
                      <th className="py-2 pr-3">PSI</th>
                      <th className="py-2 pr-3">KS Stat</th>
                      <th className="py-2 pr-3">OOR Rate</th>
                      <th className="py-2">Status</th>
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-slate-800/70 [.light_&]:divide-slate-200">
                    {latestFeatures.map((f) => (
                      <tr key={String(f.feature_name)}>
                        <td className="py-2 pr-3 font-mono">{String(f.feature_name)}</td>
                        <td className="py-2 pr-3">{String(f.feature_kind)}</td>
                        <td className="py-2 pr-3">{f.psi != null ? Number(f.psi).toFixed(4) : "—"}</td>
                        <td className="py-2 pr-3">{f.ks_stat != null ? Number(f.ks_stat).toFixed(4) : "—"}</td>
                        <td className="py-2 pr-3">{f.oor_rate != null ? `${(Number(f.oor_rate) * 100).toFixed(2)}%` : "—"}</td>
                        <td className="py-2">
                          <StatusBadge
                            status={f.status === "CRITICAL" ? "critical" : f.status === "WARNING" ? "warning" : "ok"}
                            label={String(f.status)}
                          />
                        </td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            </div>
          )}

          {tab === "performance" && (
            <div className="overflow-x-auto">
              <table className="w-full text-left text-xs">
                <thead className="border-b border-slate-800 text-slate-400 [.light_&]:border-slate-200">
                  <tr>
                    <th className="py-2 pr-3">Window</th>
                    <th className="py-2 pr-3">Evaluated</th>
                    <th className="py-2 pr-3">Temp RMSE</th>
                    <th className="py-2 pr-3">Temp MAE</th>
                    <th className="py-2 pr-3">Rain AP</th>
                    <th className="py-2">Rain Brier</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-slate-800/70 [.light_&]:divide-slate-200">
                  {(perfQ.data?.items ?? []).map((p) => (
                    <tr key={String(p.id)}>
                      <td className="py-2 pr-3">{String(p.window_hours)}h ({String(p.window_end_utc).slice(0, 10)})</td>
                      <td className="py-2 pr-3">{String(p.perf_evaluated_count)} (pos {String(p.positive_count)})</td>
                      <td className="py-2 pr-3">{p.temp_rmse != null ? `${Number(p.temp_rmse).toFixed(4)} °C` : "Undefined"}</td>
                      <td className="py-2 pr-3">{p.temp_mae != null ? `${Number(p.temp_mae).toFixed(4)} °C` : "Undefined"}</td>
                      <td className="py-2 pr-3">{p.rain_ap != null ? Number(p.rain_ap).toFixed(4) : "Undefined (single-class)"}</td>
                      <td className="py-2">{p.rain_brier != null ? Number(p.rain_brier).toFixed(4) : "Undefined"}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          )}

          {tab === "alerts" && (
            <div className="space-y-2 text-xs">
              {(alertsQ.data?.items ?? []).length === 0 ? (
                <div className="py-6 text-center text-slate-400">No monitoring alerts recorded.</div>
              ) : (
                (alertsQ.data?.items ?? []).map((a) => (
                  <div key={String(a.id)} className="flex items-center justify-between rounded-lg border border-slate-800 p-3 [.light_&]:border-slate-200">
                    <div>
                      <div className="font-semibold">{String(a.title)}</div>
                      <div className="text-slate-400">{String(a.message)}</div>
                    </div>
                    <StatusBadge
                      status={a.status === "RESOLVED" ? "ok" : a.severity === "CRITICAL" ? "critical" : "warning"}
                      label={`${String(a.severity)} (${String(a.status)})`}
                    />
                  </div>
                ))
              )}
            </div>
          )}

          {tab === "predictions" && (
            <div className="overflow-x-auto">
              <table className="w-full text-left text-xs">
                <thead className="border-b border-slate-800 text-slate-400 [.light_&]:border-slate-200">
                  <tr>
                    <th className="py-2 pr-3">Origin (UTC)</th>
                    <th className="py-2 pr-3">Mode</th>
                    <th className="py-2 pr-3">Pred Temp</th>
                    <th className="py-2 pr-3">Rain Prob</th>
                    <th className="py-2 pr-3">Actual Temp</th>
                    <th className="py-2">Label Status</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-slate-800/70 [.light_&]:divide-slate-200">
                  {(predsQ.data?.items ?? []).map((p) => (
                    <tr key={String(p.id)}>
                      <td className="py-2 pr-3 font-mono">{String(p.forecast_origin_utc).slice(0, 16)}</td>
                      <td className="py-2 pr-3">{String(p.execution_mode)}</td>
                      <td className="py-2 pr-3">{Number(p.temp_pred_c).toFixed(2)} °C</td>
                      <td className="py-2 pr-3">{(Number(p.rain_prob) * 100).toFixed(1)}%</td>
                      <td className="py-2 pr-3">{p.actual_temp_c != null ? `${Number(p.actual_temp_c).toFixed(2)} °C` : "—"}</td>
                      <td className="py-2">
                        <StatusBadge
                          status={p.label_status === "EVALUATED" ? "ok" : p.label_status === "PENDING" ? "info" : "warning"}
                          label={String(p.label_status)}
                        />
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          )}
        </div>
      </ChartContainer>
    </div>
  );
}
