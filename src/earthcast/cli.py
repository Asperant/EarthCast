"""Command-line interface for downloading and checking weather data."""

from __future__ import annotations

import argparse
import logging
from datetime import date
from pathlib import Path

from earthcast.acquisition import DownloadError, download_dataset
from earthcast.config import WeatherRequest


def _date(value: str) -> date:
    try:
        return date.fromisoformat(value)
    except ValueError as error:
        raise argparse.ArgumentTypeError("Dates must use YYYY-MM-DD format.") from error


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Download hourly ERA5 reanalysis from Open-Meteo.")
    parser.add_argument("--location", default="Antalya", help="Location label used in output filenames.")
    parser.add_argument("--latitude", type=float, default=36.8969, help="WGS84 latitude.")
    parser.add_argument("--longitude", type=float, default=30.7133, help="WGS84 longitude.")
    parser.add_argument("--start-date", type=_date, default=date(2015, 1, 1), help="Inclusive start date.")
    parser.add_argument("--end-date", type=_date, default=date(2025, 12, 31), help="Inclusive end date.")
    parser.add_argument("--data-dir", type=Path, default=Path("data"), help="Data output directory.")
    parser.add_argument("--timeout", type=float, default=60.0, help="HTTP timeout in seconds per request.")
    parser.add_argument("--retries", type=int, default=3, help="Retries for transient network and server errors.")
    parser.add_argument("--overwrite", action="store_true", help="Replace existing raw and processed outputs.")
    return parser


def main() -> int:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    args = build_parser().parse_args()
    try:
        request = WeatherRequest(
            location=args.location,
            latitude=args.latitude,
            longitude=args.longitude,
            start_date=args.start_date,
            end_date=args.end_date,
            timeout_seconds=args.timeout,
            max_retries=args.retries,
        )
        result = download_dataset(request, args.data_dir, overwrite=args.overwrite)
    except (DownloadError, FileExistsError, ValueError) as error:
        logging.error("%s", error)
        return 1

    metadata = result["metadata"]
    report = result["quality_report"]
    logging.info("Saved %s records with shape %s", len(result["data"]), tuple(result["data"].shape))
    logging.info("ERA5 grid cell: %s", metadata["location"]["api_grid_coordinates"])
    logging.info("Quality status: %s", report["status"])
    logging.info("Parquet: %s", args.data_dir / metadata["artifacts"]["processed_file"])
    logging.info("Metadata: %s", args.data_dir / metadata["artifacts"]["metadata_file"])
    return 0 if report["status"] == "passed" else 2


if __name__ == "__main__":
    raise SystemExit(main())
