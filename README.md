# EarthCast

EarthCast is a Python project for meteorological data acquisition and future forecasting research, from classical machine learning to CNN, LSTM, and Transformer models. Model training is outside the current project stage.

## Setup

The project supports Python 3.10 and newer. Create an environment and install the project with its test dependency:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -e ".[dev]"
```

Run the test suite with `pytest`.

## Historical weather data

The downloader uses the [Open-Meteo Historical Weather API](https://open-meteo.com/en/docs/historical-weather-api) and explicitly selects ERA5. ERA5 is hourly reanalysis at 0.25° (about 25 km) resolution. Reanalysis combines observations with numerical weather models; these values are not direct station observations or forecasts. Open-Meteo describes ERA5 as available from 1940 and updated with a five-day delay.

The default request is for Antalya, Türkiye (36.8969° N, 30.7133° E), from 2015-01-01 through 2025-12-31 inclusive. Open-Meteo selects a grid cell and returns its coordinates; those may differ from the requested city coordinates and are recorded in metadata.

| Stored column | API variable | Unit | Time meaning |
| --- | --- | --- | --- |
| `temperature_2m` | `temperature_2m` | °C | Instantaneous, 2 m air temperature |
| `relative_humidity_2m` | `relative_humidity_2m` | % | Instantaneous, 2 m relative humidity |
| `dew_point_2m` | `dew_point_2m` | °C | Instantaneous, 2 m dew point |
| `precipitation` | `precipitation` | mm | Sum for the preceding hour |
| `surface_pressure` | `surface_pressure` | hPa | Instantaneous surface pressure |
| `pressure_msl` | `pressure_msl` | hPa | Instantaneous mean sea level pressure |
| `wind_speed_10m` | `wind_speed_10m` | km/h | Instantaneous wind speed at 10 m |
| `wind_direction_10m` | `wind_direction_10m` | ° | Instantaneous wind direction at 10 m |
| `cloud_cover` | `cloud_cover` | % | Instantaneous total cloud cover |
| `shortwave_radiation` | `shortwave_radiation` | W/m² | Mean shortwave radiation for the preceding hour |

The source JSON response for each calendar-year request is kept under `data/raw/`. Processed hourly data is written to `data/processed/` as Parquet, with JSON metadata and a quality report alongside it. Timestamps are stored as UTC. The quality report detects missing values, duplicate rows and timestamps, unsorted times, hourly gaps, and values outside broad physical bounds. Validation reports issues without removing or correcting values.

Data files are excluded from Git. The source data is provided by Open-Meteo from ECMWF ERA5 and is licensed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/); retain attribution when sharing derived data.

Download the default dataset:

```bash
earthcast-download
```

Change the location or date range with command-line options:

```bash
earthcast-download --location "Antalya" --latitude 36.8969 --longitude 30.7133 \
  --start-date 2015-01-01 --end-date 2025-12-31
```

Use `earthcast-download --help` to see all options. Existing outputs are protected; pass `--overwrite` to replace them deliberately.
