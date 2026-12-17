import { useState } from "react";
import { useQuery } from "@tanstack/react-query";
import { api } from "../api/client";
import { EChartBox } from "../charts/EChartBox";
import { ChartContainer, ErrorState, LoadingSkeleton, StatusBadge } from "../components/UiPrimitives";

export function ModelLaboratoryPage() {
  const [taskFilter, setTaskFilter] = useState<"all" | "regression" | "classification">("all");
  const [search, setSearch] = useState("");

  const benchQ = useQuery({
    queryKey: ["research-benchmark"],
    queryFn: () => api.getResearchBenchmark(),
  });
  const sumQ = useQuery({
    queryKey: ["research-summary"],
    queryFn: api.getResearchSummary,
  });

  const rows = (benchQ.data?.unified_2023_2024 ?? []).filter((r) => {
    const t = String(r.task ?? "");
    if (taskFilter !== "all" && t !== taskFilter) return false;
    if (search && !JSON.stringify(r).toLowerCase().includes(search.toLowerCase())) return false;
    return true;
  });

  const prog = (sumQ.data?.progression as Record<string, Array<Record<string, unknown>>> | undefined) ?? {};
  const tempProg = prog.temperature_rmse_c ?? [];

  const progOption = {
    backgroundColor: "transparent",
    tooltip: { trigger: "axis" },
    grid: { left: 56, right: 24, top: 24, bottom: 72 },
    xAxis: {
      type: "category",
      data: tempProg.map((p) => `${p.task}: ${p.model}`),
      axisLabel: { color: "#94a3b8", rotate: 20, fontSize: 10 },
    },
    yAxis: {
      type: "value",
      name: "2024 RMSE (C)",
      min: 1.6,
      max: 2.1,
      axisLabel: { color: "#f59e0b" },
      splitLine: { lineStyle: { color: "rgba(148,163,184,0.12)" } },
    },
    series: [
      {
        type: "bar",
        data: tempProg.map((p) => Number(p.rmse_2024)),
        itemStyle: { color: "#f59e0b", borderRadius: [6, 6, 0, 0] },
      },
    ],
  };

  return (
    <div className="space-y-6">
      <div className="flex flex-wrap items-center justify-between gap-2 rounded-xl border border-slate-800 bg-slate-900/60 px-4 py-3 text-xs text-slate-300 [.light_&]:bg-slate-100 [.light_&]:text-slate-700 [.light_&]:border-slate-200">
        <span>
          Showing verified published benchmark records. Only the two primary production models are active inference endpoints.
        </span>
        <StatusBadge status="info" label={`${benchQ.data?.candidate_registry_count ?? 0} Executable Candidates`} />
      </div>

      {tempProg.length > 0 && (
        <ChartContainer title="Historical Temperature Progression (2024 Internal Comparison RMSE)" subtitle="Classical Baselines through Transformer Architectures">
          <EChartBox option={progOption} height={300} />
        </ChartContainer>
      )}

      <ChartContainer
        title="Unified 2023–2024 Benchmark Leaderboard"
        actions={
          <div className="flex flex-wrap items-center gap-2">
            <select
              value={taskFilter}
              onChange={(e) => setTaskFilter(e.target.value as "all" | "regression" | "classification")}
              className="rounded-lg border border-slate-700 bg-slate-950 px-2.5 py-1.5 text-xs [.light_&]:bg-white"
            >
              <option value="all">All Tasks</option>
              <option value="regression">Regression (Temperature)</option>
              <option value="classification">Classification (Precipitation)</option>
            </select>
            <input
              type="search"
              placeholder="Filter model ID..."
              value={search}
              onChange={(e) => setSearch(e.target.value)}
              className="rounded-lg border border-slate-700 bg-slate-950 px-2.5 py-1.5 text-xs [.light_&]:bg-white"
            />
          </div>
        }
      >
        {benchQ.isLoading && <LoadingSkeleton lines={5} />}
        {benchQ.isError && <ErrorState message={(benchQ.error as Error).message} />}
        {rows.length > 0 && (
          <div className="overflow-x-auto">
            <table className="w-full text-left text-xs">
              <thead className="border-b border-slate-800 text-slate-400 [.light_&]:border-slate-200">
                <tr>
                  <th className="py-2 pr-3">Model ID</th>
                  <th className="py-2 pr-3">Task</th>
                  <th className="py-2 pr-3">Period</th>
                  <th className="py-2 pr-3">RMSE / AP</th>
                  <th className="py-2 pr-3">MAE / ROC-AUC</th>
                  <th className="py-2">Status</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-800/70 [.light_&]:divide-slate-200">
                {rows.slice(0, 60).map((r, idx) => (
                  <tr key={`${String(r.model_id)}-${String(r.period)}-${idx}`} className="hover:bg-slate-800/30">
                    <td className="py-2 pr-3 font-mono font-medium">{String(r.model_id ?? "—")}</td>
                    <td className="py-2 pr-3">{String(r.task ?? "—")}</td>
                    <td className="py-2 pr-3">{String(r.period ?? "—")}</td>
                    <td className="py-2 pr-3">
                      {r.task === "regression"
                        ? r.rmse != null && r.rmse !== ""
                          ? `${Number(r.rmse).toFixed(4)} °C`
                          : "—"
                        : r.average_precision != null && r.average_precision !== ""
                          ? Number(r.average_precision).toFixed(4)
                          : "—"}
                    </td>
                    <td className="py-2 pr-3">
                      {r.task === "regression"
                        ? r.mae != null && r.mae !== ""
                          ? `${Number(r.mae).toFixed(4)} °C`
                          : "—"
                        : r.roc_auc != null && r.roc_auc !== ""
                          ? Number(r.roc_auc).toFixed(4)
                          : "—"}
                    </td>
                    <td className="py-2">
                      <StatusBadge
                        status={r.is_primary ? "ok" : "neutral"}
                        label={r.is_primary ? "Primary" : String(r.verification_status ?? "Verified")}
                      />
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        )}
      </ChartContainer>
    </div>
  );
}
