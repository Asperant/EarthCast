"""Configurable odd-sized regional meteorological grid geometry and verification."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Iterator

import numpy as np

EARTH_RADIUS_KM = 6371.0088


def haversine_distance_km(
    lat1: float | np.ndarray,
    lon1: float | np.ndarray,
    lat2: float | np.ndarray,
    lon2: float | np.ndarray,
) -> float | np.ndarray:
    """Compute great-circle distance in kilometers using the WGS-84 mean spherical radius."""
    lat1_r = np.deg2rad(lat1)
    lon1_r = np.deg2rad(lon1)
    lat2_r = np.deg2rad(lat2)
    lon2_r = np.deg2rad(lon2)
    dlat = lat2_r - lat1_r
    dlon = lon2_r - lon1_r
    a = np.sin(dlat / 2.0) ** 2 + np.cos(lat1_r) * np.cos(lat2_r) * np.sin(dlon / 2.0) ** 2
    dist = 2.0 * EARTH_RADIUS_KM * np.arcsin(np.minimum(1.0, np.sqrt(a)))
    return float(dist) if np.ndim(dist) == 0 else dist


@dataclass(frozen=True)
class RegionalGridConfig:
    """Regular odd-sized latitude-longitude regional grid specification.

    Canonical orientation places latitude descending (north to south) along axis -2
    and longitude ascending (west to east) along axis -1, matching standard raster and
    meteorological image conventions.
    """

    center_lat: float = 37.00
    center_lon: float = 30.75
    grid_height: int = 9
    grid_width: int = 9
    lat_spacing: float = 0.25
    lon_spacing: float = 0.25

    def __post_init__(self) -> None:
        if self.grid_height < 1 or self.grid_height % 2 != 1:
            raise ValueError(f"grid_height must be a positive odd integer, got {self.grid_height}")
        if self.grid_width < 1 or self.grid_width % 2 != 1:
            raise ValueError(f"grid_width must be a positive odd integer, got {self.grid_width}")
        if self.lat_spacing <= 0.0 or self.lon_spacing <= 0.0:
            raise ValueError("Grid spacing must be strictly positive")
        lats = self.latitudes
        lons = self.longitudes
        if float(lats.min()) < -90.0 or float(lats.max()) > 90.0:
            raise ValueError(f"Latitude extent out of bounds [-90, 90]: [{lats.min()}, {lats.max()}]")
        if float(lons.min()) < -180.0 or float(lons.max()) > 180.0:
            raise ValueError(f"Longitude extent out of bounds [-180, 180]: [{lons.min()}, {lons.max()}]")

    @property
    def center_row(self) -> int:
        return self.grid_height // 2

    @property
    def center_col(self) -> int:
        return self.grid_width // 2

    @property
    def n_cells(self) -> int:
        return self.grid_height * self.grid_width

    @property
    def latitudes(self) -> np.ndarray:
        """1D descending (north -> south) latitude coordinates."""
        offsets = np.arange(self.center_row, -self.center_row - 1, -1, dtype=np.float64)
        return np.round(self.center_lat + offsets * self.lat_spacing, 6)

    @property
    def longitudes(self) -> np.ndarray:
        """1D ascending (west -> east) longitude coordinates."""
        offsets = np.arange(-self.center_col, self.center_col + 1, 1, dtype=np.float64)
        return np.round(self.center_lon + offsets * self.lon_spacing, 6)

    def coordinate_mesh(self) -> tuple[np.ndarray, np.ndarray]:
        """Return 2D (H, W) latitude and longitude meshes in canonical N->S, W->E order."""
        lat_2d, lon_2d = np.meshgrid(self.latitudes, self.longitudes, indexing="ij")
        return lat_2d, lon_2d

    def iter_points_row_major(self) -> Iterator[tuple[int, int, float, float]]:
        """Yield (row, col, latitude, longitude) in canonical row-major order."""
        lats = self.latitudes
        lons = self.longitudes
        for r in range(self.grid_height):
            for c in range(self.grid_width):
                yield r, c, float(lats[r]), float(lons[c])

    def flatten_coordinates(self) -> tuple[list[float], list[float]]:
        """Return aligned flat (latitudes, longitudes) lists in row-major order."""
        lats_out: list[float] = []
        lons_out: list[float] = []
        for _, _, lat, lon in self.iter_points_row_major():
            lats_out.append(lat)
            lons_out.append(lon)
        return lats_out, lons_out

    def physical_grid_spacing_km(self) -> tuple[float, float]:
        """Return (dy_km_north_south, dx_km_east_west_at_center) for physical gradients."""
        dy_km = haversine_distance_km(
            self.center_lat - self.lat_spacing / 2.0,
            self.center_lon,
            self.center_lat + self.lat_spacing / 2.0,
            self.center_lon,
        )
        dx_km = haversine_distance_km(
            self.center_lat,
            self.center_lon - self.lon_spacing / 2.0,
            self.center_lat,
            self.center_lon + self.lon_spacing / 2.0,
        )
        return float(dy_km), float(dx_km)

    def extract_center_cell(self, array: np.ndarray) -> np.ndarray:
        """Extract the center spatial cell [..., center_row, center_col] cleanly."""
        arr = np.asarray(array)
        if arr.ndim < 2 or arr.shape[-2:] != (self.grid_height, self.grid_width):
            raise ValueError(
                f"Expected trailing spatial dimensions ({self.grid_height}, {self.grid_width}), got {arr.shape}"
            )
        return arr[..., self.center_row, self.center_col]

    def verify_coordinates(
        self,
        observed_lats: np.ndarray,
        observed_lons: np.ndarray,
        atol: float = 0.05,
    ) -> dict[str, Any]:
        """Validate returned coordinate orientation, uniqueness, spacing, and center alignment."""
        obs_lats = np.asarray(observed_lats, dtype=np.float64)
        obs_lons = np.asarray(observed_lons, dtype=np.float64)
        if obs_lats.ndim != 1 or len(obs_lats) != self.grid_height:
            raise ValueError(f"Expected {self.grid_height} latitude coordinates, got shape {obs_lats.shape}")
        if obs_lons.ndim != 1 or len(obs_lons) != self.grid_width:
            raise ValueError(f"Expected {self.grid_width} longitude coordinates, got shape {obs_lons.shape}")

        if not bool(np.all(np.diff(obs_lats) < 0)):
            raise ValueError(f"Latitudes must be strictly descending (N -> S), got {obs_lats.tolist()}")
        if not bool(np.all(np.diff(obs_lons) > 0)):
            raise ValueError(f"Longitudes must be strictly ascending (W -> E), got {obs_lons.tolist()}")

        lat_err = np.abs(obs_lats - self.latitudes)
        lon_err = np.abs(obs_lons - self.longitudes)
        max_lat_err = float(np.max(lat_err))
        max_lon_err = float(np.max(lon_err))
        if max_lat_err > atol or max_lon_err > atol:
            raise ValueError(
                f"Coordinate mismatch exceeds tolerance {atol}: max_lat_err={max_lat_err:.6f}, max_lon_err={max_lon_err:.6f}"
            )

        center_lat_err = float(abs(obs_lats[self.center_row] - self.center_lat))
        center_lon_err = float(abs(obs_lons[self.center_col] - self.center_lon))

        # Check all (H*W) coordinate pairs are strictly unique (detect nearest-land collapse)
        mesh_lat, mesh_lon = np.meshgrid(obs_lats, obs_lons, indexing="ij")
        pairs = {(round(float(a), 6), round(float(b), 6)) for a, b in zip(mesh_lat.ravel(), mesh_lon.ravel())}
        if len(pairs) != self.n_cells:
            raise ValueError(f"Duplicate spatial grid cells detected: {len(pairs)} unique of {self.n_cells}")

        return {
            "grid_height": self.grid_height,
            "grid_width": self.grid_width,
            "n_cells": self.n_cells,
            "unique_pairs": len(pairs),
            "center_row": self.center_row,
            "center_col": self.center_col,
            "center_observed_lat": float(obs_lats[self.center_row]),
            "center_observed_lon": float(obs_lons[self.center_col]),
            "max_lat_diff_deg": max_lat_err,
            "max_lon_diff_deg": max_lon_err,
            "center_lat_diff_deg": center_lat_err,
            "center_lon_diff_deg": center_lon_err,
        }

    def to_dict(self) -> dict[str, Any]:
        dy_km, dx_km = self.physical_grid_spacing_km()
        return {
            "center_lat": self.center_lat,
            "center_lon": self.center_lon,
            "grid_height": self.grid_height,
            "grid_width": self.grid_width,
            "lat_spacing_deg": self.lat_spacing,
            "lon_spacing_deg": self.lon_spacing,
            "center_row": self.center_row,
            "center_col": self.center_col,
            "n_cells": self.n_cells,
            "latitudes": self.latitudes.tolist(),
            "longitudes": self.longitudes.tolist(),
            "orientation": {"latitude": "descending_north_to_south", "longitude": "ascending_west_to_east"},
            "physical_spacing_km": {"dy_km": dy_km, "dx_km_center": dx_km},
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "RegionalGridConfig":
        return cls(
            center_lat=float(data["center_lat"]),
            center_lon=float(data["center_lon"]),
            grid_height=int(data["grid_height"]),
            grid_width=int(data["grid_width"]),
            lat_spacing=float(data.get("lat_spacing_deg", data.get("lat_spacing", 0.25))),
            lon_spacing=float(data.get("lon_spacing_deg", data.get("lon_spacing", 0.25))),
        )
