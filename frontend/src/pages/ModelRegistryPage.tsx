import { useQuery } from "@tanstack/react-query";
import { api } from "../api/client";
import { ChartContainer, ErrorState, LoadingSkeleton, StatusBadge } from "../components/UiPrimitives";

export function ModelRegistryPage() {
  const modelsQ = useQuery({ queryKey: ["models"], queryFn: api.getModels });

  if (modelsQ.isLoading) return <LoadingSkeleton lines={6} />;
  if (modelsQ.isError) return <ErrorState message={(modelsQ.error as Error).message} />;

  const m = modelsQ.data!;

  return (
    <div className="space-y-6">
      <div className="grid grid-cols-1 gap-6 lg:grid-cols-2">
        <ChartContainer
          title="Primary Temperature Model"
          subtitle="Active Production Regression Endpoint (Read-Only Frozen Identity)"
          actions={<StatusBadge status="ok" label="Active Primary" />}
        >
          <dl className="grid grid-cols-2 gap-3 text-xs">
            <div className="rounded-lg bg-slate-950/60 p-3 [.light_&]:bg-slate-100">
              <dt className="text-slate-400">Model ID</dt>
              <dd className="mt-1 font-mono font-semibold text-amber-400 [.light_&]:text-amber-700">{m.temperature.model_id}</dd>
            </div>
            <div className="rounded-lg bg-slate-950/60 p-3 [.light_&]:bg-slate-100">
              <dt className="text-slate-400">Parameters</dt>
              <dd className="mt-1 font-semibold">{m.temperature.parameter_count.toLocaleString()}</dd>
            </div>
            <div className="rounded-lg bg-slate-950/60 p-3 [.light_&]:bg-slate-100">
              <dt className="text-slate-400">Architecture</dt>
              <dd className="mt-1">{m.temperature.architecture_family}</dd>
            </div>
            <div className="rounded-lg bg-slate-950/60 p-3 [.light_&]:bg-slate-100">
              <dt className="text-slate-400">Required History</dt>
              <dd className="mt-1">{m.temperature.required_history_hours} hourly obs</dd>
            </div>
            <div className="col-span-2 rounded-lg bg-slate-950/60 p-3 [.light_&]:bg-slate-100">
              <dt className="text-slate-400">Output Semantics</dt>
              <dd className="mt-1">{m.temperature.output_semantics}</dd>
            </div>
            <div className="col-span-2 rounded-lg bg-slate-950/60 p-3 [.light_&]:bg-slate-100">
              <dt className="text-slate-400">Artifact SHA-256</dt>
              <dd className="mt-1 break-all font-mono text-[11px]">{m.temperature.artifact_sha256}</dd>
            </div>
          </dl>
        </ChartContainer>

        <ChartContainer
          title="Primary Precipitation Ensemble"
          subtitle="Active Production Classification Endpoint (Frozen Equal-Probability Ensemble)"
          actions={<StatusBadge status="ok" label="Active Primary" />}
        >
          <dl className="grid grid-cols-2 gap-3 text-xs">
            <div className="rounded-lg bg-slate-950/60 p-3 [.light_&]:bg-slate-100">
              <dt className="text-slate-400">Model ID</dt>
              <dd className="mt-1 font-mono font-semibold text-cyan-400 [.light_&]:text-cyan-700">{m.precipitation.model_id}</dd>
            </div>
            <div className="rounded-lg bg-slate-950/60 p-3 [.light_&]:bg-slate-100">
              <dt className="text-slate-400">Frozen Threshold (2023)</dt>
              <dd className="mt-1 font-semibold">{m.precipitation.frozen_threshold_2023.toFixed(2)}</dd>
            </div>
            <div className="col-span-2 rounded-lg bg-slate-950/60 p-3 [.light_&]:bg-slate-100">
              <dt className="text-slate-400">Ensemble Members & Weights ({m.precipitation.ensemble_space})</dt>
              <dd className="mt-2 grid grid-cols-2 gap-2">
                {m.precipitation.ensemble_members.map((cid) => (
                  <div key={cid} className="flex items-center justify-between rounded border border-slate-800 px-2.5 py-1.5 font-mono text-[11px] [.light_&]:border-slate-300">
                    <span>{cid}</span>
                    <span className="text-cyan-400">{m.precipitation.ensemble_weights[cid]}</span>
                  </div>
                ))}
              </dd>
            </div>
            <div className="col-span-2 rounded-lg bg-slate-950/60 p-3 [.light_&]:bg-slate-100">
              <dt className="text-slate-400">Artifact SHA-256</dt>
              <dd className="mt-1 break-all font-mono text-[11px]">{m.precipitation.artifact_sha256}</dd>
            </div>
          </dl>
        </ChartContainer>
      </div>

      <ChartContainer title="Production Inference Pipeline Architecture" subtitle="Shared causal feature preparation feeding both frozen model bundles">
        <div className="grid grid-cols-1 gap-4 md:grid-cols-3 text-xs">
          <div className="rounded-xl border border-slate-700 bg-slate-950/70 p-4 [.light_&]:bg-slate-50 [.light_&]:border-slate-300">
            <div className="font-semibold text-slate-200 [.light_&]:text-slate-900">1. Causal Inputs & Preprocessing</div>
            <ul className="mt-2 space-y-1 text-slate-400">
              <li>• 169h Legacy Hourly (140F Tabular)</li>
              <li>• 12h Regional 9×9×11 Tensor</li>
              <li>• 3 Static Geo Channels (Antalya)</li>
              <li>• Zero-Fit Frozen Scalers</li>
            </ul>
          </div>
          <div className="rounded-xl border border-amber-500/40 bg-amber-500/10 p-4">
            <div className="font-semibold text-amber-300 [.light_&]:text-amber-800">2A. Temperature Branch</div>
            <ul className="mt-2 space-y-1 text-amber-100/80 [.light_&]:text-amber-900">
              <li>• reg_t12_flat_140f_mlp (81,665 params)</li>
              <li>• Flat Regional Snapshot + 140F</li>
              <li>• Output: Temp at t+24h (°C)</li>
            </ul>
          </div>
          <div className="rounded-xl border border-cyan-500/40 bg-cyan-500/10 p-4">
            <div className="font-semibold text-cyan-300 [.light_&]:text-cyan-800">2B. Precipitation Ensemble</div>
            <ul className="mt-2 space-y-1 text-cyan-100/80 [.light_&]:text-cyan-900">
              <li>• 4× Spatiotemporal Models (0.25 each)</li>
              <li>• Equal-Probability Fusion</li>
              <li>• Output: P(rain ≥ 1.0mm, t+1..24h)</li>
            </ul>
          </div>
        </div>
      </ChartContainer>
    </div>
  );
}
