import { useQuery } from "@tanstack/react-query";
import { api } from "../api/client";
import { ChartContainer, ErrorState, LoadingSkeleton, MetricCard, StatusBadge } from "../components/UiPrimitives";

export function SystemHealthPage() {
  const readyQ = useQuery({ queryKey: ["health-ready"], queryFn: api.getReady });
  const sysQ = useQuery({ queryKey: ["monitoring-system"], queryFn: api.getMonitoringSystem });

  if (readyQ.isLoading || sysQ.isLoading) return <LoadingSkeleton lines={5} />;
  if (readyQ.isError) return <ErrorState message={(readyQ.error as Error).message} />;

  const r = readyQ.data!;
  const s = sysQ.data ?? {};

  return (
    <div className="space-y-6">
      <div className="grid grid-cols-1 gap-4 sm:grid-cols-2 lg:grid-cols-4">
        <MetricCard
          label="API Readiness"
          value={r.ready ? "READY" : "DEGRADED"}
          badge={<StatusBadge status={r.ready ? "ok" : "critical"} label={r.model_release} />}
        />
        <MetricCard label="CPU Threads" value={String(s.cpu_threads ?? "—")} sublabel={`Max concurrent: ${String(s.max_concurrent_inferences ?? "—")}`} />
        <MetricCard label="Max Batch / Request" value={`${String(s.max_batch_size ?? "—")} / 10 MB`} />
        <MetricCard label="Retention Policy" value={`${String(s.retention_max_rows ?? "—")} rows`} sublabel="SQLite WAL mode" />
      </div>

      <ChartContainer title="Subsystem Verification Status" subtitle="Production bundles, preprocessing, replay isolation, and Prometheus telemetry">
        <div className="grid grid-cols-1 gap-3 sm:grid-cols-2 text-xs">
          <div className="flex items-center justify-between rounded-lg border border-slate-800 p-3 [.light_&]:border-slate-200">
            <span>Temperature Bundle (reg_t12_flat_140f_mlp)</span>
            <StatusBadge status={r.temperature_ready ? "ok" : "critical"} label={r.temperature_ready ? "Verified" : "Error"} />
          </div>
          <div className="flex items-center justify-between rounded-lg border border-slate-800 p-3 [.light_&]:border-slate-200">
            <span>Precipitation Ensemble (4× Spatiotemporal)</span>
            <StatusBadge status={r.precipitation_ready ? "ok" : "critical"} label={r.precipitation_ready ? "Verified" : "Error"} />
          </div>
          <div className="flex items-center justify-between rounded-lg border border-slate-800 p-3 [.light_&]:border-slate-200">
            <span>Frozen Preprocessing State</span>
            <StatusBadge status={r.preprocessing_ready ? "ok" : "critical"} label={r.preprocessing_ready ? "Verified" : "Error"} />
          </div>
          <div className="flex items-center justify-between rounded-lg border border-slate-800 p-3 [.light_&]:border-slate-200">
            <span>Historical Replay (2023–2024 Only)</span>
            <StatusBadge status={r.replay_ready ? "ok" : "warning"} label={r.replay_ready ? "Ready" : "Disabled"} />
          </div>
        </div>
        <div className="mt-4 text-xs text-slate-400">
          Prometheus metrics endpoint: <a href="/metrics" target="_blank" rel="noreferrer" className="text-cyan-400 underline">/metrics</a> • OpenAPI docs: <a href="/docs" target="_blank" rel="noreferrer" className="text-cyan-400 underline">/docs</a>
        </div>
      </ChartContainer>
    </div>
  );
}
