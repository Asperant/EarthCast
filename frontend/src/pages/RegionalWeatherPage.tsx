import { useEffect, useState } from "react";
import { useQuery } from "@tanstack/react-query";
import { Pause, Play } from "lucide-react";
import { api } from "../api/client";
import { EChartBox } from "../charts/EChartBox";
import {
  ChartContainer,
  ErrorState,
  LoadingSkeleton,
  StatusBadge,
} from "../components/UiPrimitives";

export function RegionalWeatherPage() {
  const [channel, setChannel] = useState("temperature_2m");
  const [dateStr, setDateStr] = useState("2024-01-15");
  const [hourStr, setHourStr] = useState("12");
  const [frameIdx, setFrameIdx] = useState(11);
  const [playing, setPlaying] = useState(false);

  const endTimestamp = `${dateStr}T${hourStr.padStart(2, "0")}:00:00Z`;

  const channelsQ = useQuery({ queryKey: ["regional-channels"], queryFn: api.getRegionalChannels });
  const historyQ = useQuery({
    queryKey: ["regional-history", endTimestamp, channel],
    queryFn: () => api.getRegionalHistory(endTimestamp, channel, 12),
  });

  useEffect(() => {
    if (!playing || !historyQ.data) return;
    const id = window.setInterval(() => {
      setFrameIdx((prev) => (prev + 1) % historyQ.data!.frames.length);
    }, 850);
    return () => window.clearInterval(id);
  }, [playing, historyQ.data]);

  const currentFrame = historyQ.data?.frames[frameIdx] ?? historyQ.data?.frames[historyQ.data.frames.length - 1];

  const heatmapData: Array<[number, number, number]> = [];
  if (currentFrame) {
    // ECharts y-axis bottom-to-top, latitudes_n_to_s is 38.00 down to 36.00 -> reverse row index for North-up!
    const rows = currentFrame.grid.length;
    for (let r = 0; r < rows; r++) {
      for (let c = 0; c < currentFrame.grid[r].length; c++) {
        heatmapData.push([c, rows - 1 - r, currentFrame.grid[r][c]]);
      }
    }
  }

  const latsAsc = historyQ.data ? [...historyQ.data.latitudes_n_to_s].reverse().map((v) => v.toFixed(2)) : [];
  const lonsAsc = historyQ.data ? historyQ.data.longitudes_w_to_e.map((v) => v.toFixed(2)) : [];

  const heatmapOption = {
    backgroundColor: "transparent",
    tooltip: {
      position: "top",
      formatter: (p: { value: [number, number, number] }) => {
        const [col, yIdx, val] = p.value;
        const lat = latsAsc[yIdx] ?? "";
        const lon = lonsAsc[col] ?? "";
        const isCenter = col === 4 && yIdx === 4 ? " (Antalya Center)" : "";
        return `${lat}°N, ${lon}°E${isCenter}<br/>Value: <b>${val.toFixed(2)} ${historyQ.data?.channel.unit ?? ""}</b>`;
      },
    },
    grid: { top: 20, bottom: 56, left: 56, right: 24 },
    xAxis: { type: "category", data: lonsAsc, name: "Lon (°E)", axisLabel: { color: "#94a3b8" } },
    yAxis: { type: "category", data: latsAsc, name: "Lat (°N)", axisLabel: { color: "#94a3b8" } },
    visualMap: {
      min: historyQ.data?.global_min ?? 0,
      max: historyQ.data?.global_max ?? 1,
      calculable: true,
      orient: "horizontal",
      left: "center",
      bottom: 0,
      textStyle: { color: "#94a3b8" },
      inRange: { color: ["#0f172a", "#0284c7", "#22d3ee", "#f59e0b", "#ef4444"] },
    },
    series: [
      {
        name: channel,
        type: "heatmap",
        data: heatmapData,
        label: { show: true, formatter: (p: { value: [number, number, number] }) => p.value[2].toFixed(1), fontSize: 10 },
      },
      {
        name: "Antalya Center",
        type: "scatter",
        data: [[4, 4]],
        symbolSize: 18,
        itemStyle: { color: "transparent", borderColor: "#ffffff", borderWidth: 2 },
      },
    ],
  };

  return (
    <div className="space-y-6">
      <div className="flex flex-wrap items-center justify-between gap-3 rounded-xl border border-cyan-500/30 bg-cyan-500/10 px-4 py-3 text-xs text-cyan-100 [.light_&]:text-cyan-900">
        <span>
          <strong>ERA5 9×9 Reanalysis Observation Field</strong> (2023–2024 Physical Values) — Not a spatial forecast map; EarthCast forecasts the center cell (37.00°N, 30.75°E).
        </span>
        <StatusBadge status="info" label="Physical Units" />
      </div>

      <ChartContainer title="Field Controls & 12-Hour Playback">
        <div className="grid grid-cols-1 gap-3 sm:grid-cols-4">
          <div>
            <label className="block text-xs text-slate-400">Meteorological Channel</label>
            <select
              value={channel}
              onChange={(e) => setChannel(e.target.value)}
              className="mt-1 w-full rounded-lg border border-slate-700 bg-slate-950 px-3 py-2 text-sm [.light_&]:bg-white [.light_&]:border-slate-300"
            >
              {(channelsQ.data?.channels ?? []).map((c) => (
                <option key={c.id} value={c.id}>
                  {c.label} ({c.unit})
                </option>
              ))}
            </select>
          </div>
          <div>
            <label className="block text-xs text-slate-400">End Date (2023–2024 UTC)</label>
            <input
              type="date"
              min="2023-01-01"
              max="2024-12-31"
              value={dateStr}
              onChange={(e) => setDateStr(e.target.value)}
              className="mt-1 w-full rounded-lg border border-slate-700 bg-slate-950 px-3 py-2 text-sm [.light_&]:bg-white [.light_&]:border-slate-300"
            />
          </div>
          <div>
            <label className="block text-xs text-slate-400">End Hour (UTC)</label>
            <select
              value={hourStr}
              onChange={(e) => setHourStr(e.target.value)}
              className="mt-1 w-full rounded-lg border border-slate-700 bg-slate-950 px-3 py-2 text-sm [.light_&]:bg-white [.light_&]:border-slate-300"
            >
              {Array.from({ length: 24 }).map((_, h) => (
                <option key={h} value={String(h)}>
                  {String(h).padStart(2, "0")}:00 UTC
                </option>
              ))}
            </select>
          </div>
          <div className="flex items-end gap-2">
            <button
              type="button"
              onClick={() => setPlaying((p) => !p)}
              className="inline-flex flex-1 items-center justify-center gap-1.5 rounded-lg bg-cyan-500 px-3 py-2 text-sm font-medium text-slate-950 hover:bg-cyan-400"
            >
              {playing ? <Pause className="h-4 w-4" /> : <Play className="h-4 w-4" />}
              {playing ? "Pause" : "Play 12h"}
            </button>
          </div>
        </div>
        {historyQ.data && (
          <div className="mt-4 flex items-center gap-3 text-xs text-slate-400">
            <span>Frame {frameIdx + 1}/12:</span>
            <input
              type="range"
              min={0}
              max={historyQ.data.frames.length - 1}
              value={frameIdx}
              onChange={(e) => setFrameIdx(Number(e.target.value))}
              className="flex-1"
            />
            <span className="font-mono text-slate-200 [.light_&]:text-slate-800">
              {currentFrame?.timestamp_utc}
            </span>
          </div>
        )}
      </ChartContainer>

      <ChartContainer
        title={historyQ.data ? `${historyQ.data.channel.label} (${historyQ.data.channel.unit})` : "9×9 Regional Grid"}
        subtitle={
          currentFrame
            ? `Antalya Center Cell (37.00°N, 30.75°E): ${currentFrame.center_value.toFixed(2)} ${historyQ.data?.channel.unit}`
            : undefined
        }
      >
        {historyQ.isLoading && <LoadingSkeleton lines={6} />}
        {historyQ.isError && <ErrorState message={(historyQ.error as Error).message} onRetry={() => historyQ.refetch()} />}
        {historyQ.data && <EChartBox option={heatmapOption} height={420} />}
      </ChartContainer>
    </div>
  );
}
