import { useState, type ReactNode } from "react";
import { NavLink, useLocation } from "react-router-dom";
import { useQuery } from "@tanstack/react-query";
import {
  Activity,
  BookOpen,
  CloudRain,
  Compass,
  Database,
  FlaskConical,
  History,
  LayoutDashboard,
  Map,
  Menu,
  Moon,
  Server,
  Sun,
  X,
} from "lucide-react";
import { api } from "../api/client";
import { StatusBadge } from "./UiPrimitives";

const NAV_GROUPS = [
  {
    title: "FORECASTING",
    items: [
      { to: "/", label: "Overview", icon: LayoutDashboard },
      { to: "/forecast", label: "Forecast Studio", icon: CloudRain },
      { to: "/regional", label: "Regional Weather", icon: Map },
      { to: "/history", label: "Historical Analysis", icon: History },
    ],
  },
  {
    title: "MACHINE LEARNING",
    items: [
      { to: "/laboratory", label: "Model Laboratory", icon: FlaskConical },
      { to: "/models", label: "Model Registry", icon: Database },
      { to: "/monitoring", label: "ML Monitoring", icon: Activity },
    ],
  },
  {
    title: "PLATFORM",
    items: [
      { to: "/system", label: "System Health", icon: Server },
      { to: "/research", label: "Research & Methodology", icon: BookOpen },
    ],
  },
];

const ROUTE_TITLES: Record<string, string> = {
  "/": "Overview",
  "/forecast": "Forecast Studio",
  "/regional": "Regional Weather",
  "/history": "Historical Analysis",
  "/laboratory": "Model Laboratory",
  "/models": "Model Registry",
  "/monitoring": "ML Monitoring",
  "/system": "System Health",
  "/research": "Research & Methodology",
};

export function AppShell({ children }: { children: ReactNode }) {
  const [sidebarOpen, setSidebarOpen] = useState(false);
  const [isLight, setIsLight] = useState(false);
  const location = useLocation();

  const readyQuery = useQuery({
    queryKey: ["health-ready"],
    queryFn: api.getReady,
    refetchInterval: 30000,
  });

  const toggleTheme = () => {
    const html = document.documentElement;
    if (isLight) {
      html.classList.remove("light");
      html.classList.add("dark");
      setIsLight(false);
    } else {
      html.classList.remove("dark");
      html.classList.add("light");
      setIsLight(true);
    }
  };

  const pageTitle = ROUTE_TITLES[location.pathname] ?? "EarthCast";

  const navContent = (
    <div className="flex h-full flex-col justify-between p-4">
      <div className="space-y-6">
        <div className="flex items-center gap-2.5 px-2">
          <div className="flex h-8 w-8 items-center justify-center rounded-lg bg-cyan-500/20 text-cyan-400">
            <Compass className="h-5 w-5" />
          </div>
          <div>
            <div className="text-sm font-bold tracking-tight text-slate-100 [.light_&]:text-slate-900">
              EarthCast
            </div>
            <div className="text-[11px] text-slate-400">Antalya ERA5 Platform</div>
          </div>
        </div>

        <nav aria-label="Main Navigation" className="space-y-5">
          {NAV_GROUPS.map((group) => (
            <div key={group.title}>
              <div className="px-2 text-[11px] font-semibold tracking-wider text-slate-500">
                {group.title}
              </div>
              <ul className="mt-1.5 space-y-1">
                {group.items.map((item) => {
                  const Icon = item.icon;
                  return (
                    <li key={item.to}>
                      <NavLink
                        to={item.to}
                        end={item.to === "/"}
                        onClick={() => setSidebarOpen(false)}
                        className={({ isActive }) =>
                          `flex items-center gap-2.5 rounded-lg px-2.5 py-2 text-sm font-medium transition-colors ${
                            isActive
                              ? "bg-cyan-500/15 text-cyan-300 [.light_&]:bg-cyan-50 [.light_&]:text-cyan-700"
                              : "text-slate-300 hover:bg-slate-800/70 hover:text-slate-100 [.light_&]:text-slate-700 [.light_&]:hover:bg-slate-100"
                          }`
                        }
                      >
                        <Icon className="h-4 w-4 shrink-0" />
                        <span>{item.label}</span>
                      </NavLink>
                    </li>
                  );
                })}
              </ul>
            </div>
          ))}
        </nav>
      </div>

      <div className="rounded-xl border border-slate-800 bg-slate-900/60 p-3 text-xs text-slate-400 [.light_&]:bg-slate-50 [.light_&]:border-slate-200">
        <div className="font-medium text-slate-200 [.light_&]:text-slate-800">earthcast-v1.0.0</div>
        <div className="mt-0.5">24h Temp + Rain Ensemble</div>
      </div>
    </div>
  );

  return (
    <div className="flex min-h-screen bg-slate-950 text-slate-100 [.light_&]:bg-slate-50 [.light_&]:text-slate-900">
      {/* Desktop Sidebar */}
      <aside className="hidden w-64 shrink-0 border-r border-slate-800/80 bg-slate-900/50 lg:block [.light_&]:bg-white [.light_&]:border-slate-200">
        {navContent}
      </aside>

      {/* Mobile Drawer */}
      {sidebarOpen && (
        <div className="fixed inset-0 z-50 flex lg:hidden">
          <div className="fixed inset-0 bg-black/60" onClick={() => setSidebarOpen(false)} />
          <aside className="relative z-10 w-64 bg-slate-900 [.light_&]:bg-white">
            <button
              type="button"
              aria-label="Close navigation"
              onClick={() => setSidebarOpen(false)}
              className="absolute right-3 top-3 rounded-lg p-1 text-slate-400 hover:bg-slate-800"
            >
              <X className="h-5 w-5" />
            </button>
            {navContent}
          </aside>
        </div>
      )}

      {/* Main Content */}
      <div className="flex min-w-0 flex-1 flex-col">
        <header className="sticky top-0 z-30 flex h-14 items-center justify-between border-b border-slate-800/80 bg-slate-950/90 px-4 backdrop-blur-sm sm:px-6 [.light_&]:bg-white/90 [.light_&]:border-slate-200">
          <div className="flex items-center gap-3">
            <button
              type="button"
              aria-label="Open navigation"
              onClick={() => setSidebarOpen(true)}
              className="rounded-lg p-1.5 text-slate-300 hover:bg-slate-800 lg:hidden [.light_&]:text-slate-700 [.light_&]:hover:bg-slate-100"
            >
              <Menu className="h-5 w-5" />
            </button>
            <div>
              <div className="text-[11px] uppercase tracking-wider text-slate-500">
                EarthCast / {pageTitle}
              </div>
              <h1 className="text-base font-semibold text-slate-100 [.light_&]:text-slate-900">
                {pageTitle}
              </h1>
            </div>
          </div>

          <div className="flex items-center gap-2.5">
            {readyQuery.data?.ready ? (
              <StatusBadge status="ok" label="API Ready" />
            ) : readyQuery.isError ? (
              <StatusBadge status="critical" label="API Offline" />
            ) : (
              <StatusBadge status="neutral" label="Checking..." />
            )}
            <button
              type="button"
              aria-label="Toggle color theme"
              onClick={toggleTheme}
              className="rounded-lg border border-slate-700/80 p-1.5 text-slate-300 hover:bg-slate-800 [.light_&]:border-slate-300 [.light_&]:text-slate-700 [.light_&]:hover:bg-slate-100"
            >
              {isLight ? <Moon className="h-4 w-4" /> : <Sun className="h-4 w-4" />}
            </button>
          </div>
        </header>

        <main className="flex-1 p-4 sm:p-6">
          <div className="mx-auto max-w-7xl space-y-6">{children}</div>
        </main>
      </div>
    </div>
  );
}
