import type { ReactNode } from "react";
import { AlertTriangle, Info, RefreshCw } from "lucide-react";

type Accent = "slate" | "amber" | "cyan" | "emerald" | "rose";

const ACCENT_MAP: Record<Accent, string> = {
  slate: "border-slate-700/80 dark:border-slate-800",
  amber: "border-amber-500/40",
  cyan: "border-cyan-500/40",
  emerald: "border-emerald-500/40",
  rose: "border-rose-500/40",
};

export function MetricCard({
  label,
  value,
  sublabel,
  accent = "slate",
  badge,
}: {
  label: string;
  value: ReactNode;
  sublabel?: string;
  accent?: Accent;
  badge?: ReactNode;
}) {
  return (
    <div
      className={`rounded-xl border bg-slate-900/75 p-4 shadow-sm backdrop-blur-sm [.light_&]:bg-white [.light_&]:border-slate-200 ${ACCENT_MAP[accent]}`}
    >
      <div className="flex items-start justify-between gap-2">
        <span className="text-xs font-medium uppercase tracking-wider text-slate-400 [.light_&]:text-slate-500">
          {label}
        </span>
        {badge}
      </div>
      <div className="mt-2 text-2xl font-semibold tracking-tight text-slate-50 [.light_&]:text-slate-900">
        {value}
      </div>
      {sublabel && (
        <div className="mt-1 text-xs text-slate-400 [.light_&]:text-slate-500">{sublabel}</div>
      )}
    </div>
  );
}

export function ChartContainer({
  title,
  subtitle,
  actions,
  children,
  className = "",
}: {
  title: string;
  subtitle?: string;
  actions?: ReactNode;
  children: ReactNode;
  className?: string;
}) {
  return (
    <section
      className={`rounded-xl border border-slate-800 bg-slate-900/75 p-4 shadow-sm [.light_&]:bg-white [.light_&]:border-slate-200 ${className}`}
    >
      <div className="mb-3 flex flex-wrap items-center justify-between gap-2">
        <div>
          <h2 className="text-sm font-semibold text-slate-100 [.light_&]:text-slate-900">{title}</h2>
          {subtitle && (
            <p className="text-xs text-slate-400 [.light_&]:text-slate-500">{subtitle}</p>
          )}
        </div>
        {actions && <div className="flex items-center gap-2">{actions}</div>}
      </div>
      {children}
    </section>
  );
}

export function StatusBadge({
  status,
  label,
}: {
  status: "ok" | "warning" | "critical" | "info" | "neutral";
  label: string;
}) {
  const styles = {
    ok: "bg-emerald-500/15 text-emerald-300 border-emerald-500/30 [.light_&]:text-emerald-700 [.light_&]:bg-emerald-50",
    warning: "bg-amber-500/15 text-amber-300 border-amber-500/30 [.light_&]:text-amber-700 [.light_&]:bg-amber-50",
    critical: "bg-rose-500/15 text-rose-300 border-rose-500/30 [.light_&]:text-rose-700 [.light_&]:bg-rose-50",
    info: "bg-cyan-500/15 text-cyan-300 border-cyan-500/30 [.light_&]:text-cyan-700 [.light_&]:bg-cyan-50",
    neutral: "bg-slate-700/40 text-slate-300 border-slate-600/50 [.light_&]:text-slate-700 [.light_&]:bg-slate-100",
  }[status];

  return (
    <span className={`inline-flex items-center rounded-full border px-2.5 py-0.5 text-xs font-medium ${styles}`}>
      {label}
    </span>
  );
}

export function ScientificLimitationNotice({ compact = false }: { compact?: boolean }) {
  return (
    <div
      role="note"
      aria-label="Scientific Scope and Operational Limitations"
      className="flex items-start gap-3 rounded-xl border border-amber-500/30 bg-amber-500/10 px-4 py-3 text-xs text-amber-100 [.light_&]:bg-amber-50 [.light_&]:text-amber-900"
    >
      <Info className="mt-0.5 h-4 w-4 shrink-0 text-amber-400 [.light_&]:text-amber-600" />
      <div className="space-y-1">
        <p className="font-medium">
          Retrospective Research Model (earthcast-v1.0.0) — Antalya Region Only (37.00°N, 30.75°E)
        </p>
        {!compact && (
          <p className="text-amber-200/80 [.light_&]:text-amber-800">
            Temperature predicts a single point at t+24h (not a 24h trajectory). Precipitation predicts binary
            probability P(cumulative rain t+1h..t+24h ≥ 1.0 mm) at frozen threshold 0.40 (not rainfall amount in mm).
            Historical replay is strictly restricted to 2023–2024; 2025 holdout observations are excluded from runtime serving.
          </p>
        )}
      </div>
    </div>
  );
}

export function LoadingSkeleton({ lines = 3 }: { lines?: number }) {
  return (
    <div className="animate-pulse space-y-3 rounded-xl border border-slate-800 bg-slate-900/50 p-4 [.light_&]:bg-slate-100 [.light_&]:border-slate-200">
      {Array.from({ length: lines }).map((_, idx) => (
        <div key={idx} className="h-4 rounded bg-slate-800 [.light_&]:bg-slate-200" />
      ))}
    </div>
  );
}

export function EmptyState({ title, description }: { title: string; description: string }) {
  return (
    <div className="flex flex-col items-center justify-center rounded-xl border border-dashed border-slate-700 p-8 text-center [.light_&]:border-slate-300">
      <p className="text-sm font-medium text-slate-200 [.light_&]:text-slate-800">{title}</p>
      <p className="mt-1 max-w-md text-xs text-slate-400 [.light_&]:text-slate-500">{description}</p>
    </div>
  );
}

export function ErrorState({ message, onRetry }: { message: string; onRetry?: () => void }) {
  return (
    <div
      role="alert"
      className="flex items-center justify-between gap-3 rounded-xl border border-rose-500/40 bg-rose-500/10 px-4 py-3 text-xs text-rose-200 [.light_&]:bg-rose-50 [.light_&]:text-rose-800"
    >
      <div className="flex items-center gap-2">
        <AlertTriangle className="h-4 w-4 shrink-0 text-rose-400" />
        <span>{message}</span>
      </div>
      {onRetry && (
        <button
          type="button"
          onClick={onRetry}
          className="inline-flex items-center gap-1 rounded-lg border border-rose-400/40 px-2.5 py-1 font-medium hover:bg-rose-500/20"
        >
          <RefreshCw className="h-3 w-3" /> Retry
        </button>
      )}
    </div>
  );
}
