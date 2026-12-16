import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import { BrowserRouter, Navigate, Route, Routes } from "react-router-dom";
import { AppShell } from "../components/AppShell";
import { ForecastStudioPage } from "../pages/ForecastStudioPage";
import { HistoricalAnalysisPage } from "../pages/HistoricalAnalysisPage";
import { ModelLaboratoryPage } from "../pages/ModelLaboratoryPage";
import { ModelRegistryPage } from "../pages/ModelRegistryPage";
import { MonitoringPage } from "../pages/MonitoringPage";
import { OverviewPage } from "../pages/OverviewPage";
import { RegionalWeatherPage } from "../pages/RegionalWeatherPage";
import { ResearchPage } from "../pages/ResearchPage";
import { SystemHealthPage } from "../pages/SystemHealthPage";

const queryClient = new QueryClient({
  defaultOptions: {
    queries: {
      retry: 1,
      staleTime: 15000,
    },
  },
});

export function App() {
  return (
    <QueryClientProvider client={queryClient}>
      <BrowserRouter>
        <AppShell>
          <Routes>
            <Route path="/" element={<OverviewPage />} />
            <Route path="/forecast" element={<ForecastStudioPage />} />
            <Route path="/regional" element={<RegionalWeatherPage />} />
            <Route path="/history" element={<HistoricalAnalysisPage />} />
            <Route path="/laboratory" element={<ModelLaboratoryPage />} />
            <Route path="/models" element={<ModelRegistryPage />} />
            <Route path="/monitoring" element={<MonitoringPage />} />
            <Route path="/system" element={<SystemHealthPage />} />
            <Route path="/research" element={<ResearchPage />} />
            <Route path="*" element={<Navigate to="/" replace />} />
          </Routes>
        </AppShell>
      </BrowserRouter>
    </QueryClientProvider>
  );
}
