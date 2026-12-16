# EarthCast Web Platform (`frontend/`)

- **Stack**: React 19, TypeScript, Vite 6, Tailwind CSS v4, Apache ECharts (SVG renderer), TanStack Query, Zod, React Router.
- **Routes**:
  - `/` (`OverviewPage`): Active release, holdout/comparison metrics, live sample replay forecast, performance progression chart.
  - `/forecast` (`ForecastStudioPage`): Permitted 2023–2024 UTC replay and validated supplied-JSON inference with actual observation verification.
  - `/regional` (`RegionalWeatherPage`): 9×9 physical ERA5 observation heatmap (including derived 10m wind direction) with 12h playback.
  - `/history` (`HistoricalAnalysisPage`): Bounded 2023–2024 multi-origin evaluation and error trajectory.
  - `/laboratory` (`ModelLaboratoryPage`): Unified benchmark leaderboard and progression charts.
  - `/models` (`ModelRegistryPage`): Read-only frozen primary model and ensemble specifications.
  - `/monitoring` (`MonitoringPage`): Drift (PSI/KS/Wasserstein), rolling performance, alerts, prediction log, and replay simulator.
  - `/system` (`SystemHealthPage`): API readiness, concurrency/byte limits, retention policy, Prometheus & OpenAPI links.
  - `/research` (`ResearchPage`): Dataset summary and allowlisted research figures gallery.
- **Reverse Proxy**: `frontend/nginx.conf` proxies `/api/`, `/health/`, `/docs`, `/openapi.json`, and `/metrics` to `earthcast-api:8000` with SPA fallback.
