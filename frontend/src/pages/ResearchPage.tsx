import { useQuery } from "@tanstack/react-query";
import { api } from "../api/client";
import { ChartContainer, ErrorState, LoadingSkeleton, StatusBadge } from "../components/UiPrimitives";

export function ResearchPage() {
  const sumQ = useQuery({ queryKey: ["research-summary"], queryFn: api.getResearchSummary });
  const figsQ = useQuery({ queryKey: ["research-figures"], queryFn: api.getResearchFigures });

  if (sumQ.isLoading) return <LoadingSkeleton lines={6} />;
  if (sumQ.isError) return <ErrorState message={(sumQ.error as Error).message} />;

  const ds = (sumQ.data?.dataset as Record<string, unknown>) ?? {};

  return (
    <div className="space-y-6">
      <ChartContainer
        title="EarthCast Research & Methodology (Tasks 01–18)"
        subtitle="Strict temporal split: 2015–2022 Train • 2023 Development • 2024 Internal Comparison • 2025 Holdout (Audited)"
        actions={<StatusBadge status="info" label="379+ Figures" />}
      >
        <div className="grid grid-cols-1 gap-4 sm:grid-cols-4 text-xs">
          <div className="rounded-lg bg-slate-950/60 p-3 [.light_&]:bg-slate-100">
            <div className="text-slate-400">Regional Store</div>
            <div className="mt-1 font-mono">{String(ds.regional_store ?? "era5_9x9_2015_2024.zarr")}</div>
          </div>
          <div className="rounded-lg bg-slate-950/60 p-3 [.light_&]:bg-slate-100">
            <div className="text-slate-400">Training Origins (2015–2022)</div>
            <div className="mt-1 text-base font-semibold">{Number(ds.train_origins ?? 69936).toLocaleString()}</div>
          </div>
          <div className="rounded-lg bg-slate-950/60 p-3 [.light_&]:bg-slate-100">
            <div className="text-slate-400">Dev Origins (2023)</div>
            <div className="mt-1 text-base font-semibold">{Number(ds.dev_origins_2023 ?? 8736).toLocaleString()}</div>
          </div>
          <div className="rounded-lg bg-slate-950/60 p-3 [.light_&]:bg-slate-100">
            <div className="text-slate-400">Comparison Origins (2024)</div>
            <div className="mt-1 text-base font-semibold">{Number(ds.comparison_origins_2024 ?? 8760).toLocaleString()}</div>
          </div>
        </div>
      </ChartContainer>

      <ChartContainer
        title="Allowlisted Research & Production Figures"
        subtitle={figsQ.data ? `${figsQ.data.count} verified figures available` : "Loading figure catalog..."}
      >
        {figsQ.data && (
          <div className="grid grid-cols-1 gap-4 sm:grid-cols-2 lg:grid-cols-3">
            {figsQ.data.items.slice(0, 12).map((fig) => (
              <figure key={fig.figure_id} className="overflow-hidden rounded-xl border border-slate-800 bg-slate-950/60 [.light_&]:bg-slate-50 [.light_&]:border-slate-200">
                <img src={fig.url} alt={fig.filename} loading="lazy" className="h-44 w-full object-contain bg-white p-1" />
                <figcaption className="px-3 py-2 text-[11px] text-slate-300 [.light_&]:text-slate-700">
                  <div className="truncate font-mono font-medium">{fig.filename}</div>
                  <div className="text-slate-500">{fig.category}</div>
                </figcaption>
              </figure>
            ))}
          </div>
        )}
      </ChartContainer>
    </div>
  );
}
