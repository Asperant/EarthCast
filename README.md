# EarthCast

EarthCast is a Python research project for meteorological data engineering and weather forecasting. The current dataset task prepares retrospective ERA5 inputs for later comparison of classical statistical methods and deep learning architectures. Model training has not started.

## Forecasting problem

Given weather information available at or before a UTC forecast origin t, predict 2 m air temperature exactly 24 hours later. The target column is target_temperature_24h. Both the forecast origin and target timestamp are preserved. The horizon is configurable for later experiments.

## Current status

- Completed: Open-Meteo ERA5 hourly acquisition, source quality checks, training-period EDA, temporal features, chronological dataset preparation, and leakage tests.
- Planned: persistence and climatology baselines, linear regression, model evaluation, then neural and spatiotemporal architectures.

## Dataset

The source is the Open-Meteo Historical Weather API using the ERA5 reanalysis model. The requested Antalya coordinates are 36.8969° N, 30.7133° E; the API returned the ERA5 grid cell at 37.0° N, 30.75° E and 53 m elevation. ERA5 is a gridded reanalysis, not an exact Antalya station measurement or a real-time forecast. The returned source is attributed under CC BY 4.0.

The hourly observations cover 2015-01-01 through 2025-12-31 in UTC. Precipitation is the preceding-hour sum; shortwave radiation is the preceding-hour mean; the other source weather values are instantaneous at their timestamps. Source variables and units are recorded in reports/data/split-manifest.json and reports/features/feature-manifest.json.

Raw downloads, processed source data, and generated Parquet datasets are local artifacts excluded from Git. Small numerical reports and EDA figures are tracked.

## Installation

The project supports Python 3.10 and newer. The implementation was run with Python 3.10.12.

~~~bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -e ".[dev]"
pytest
~~~

## Reproduction

Download source data only when the local ERA5 dataset is absent:

~~~bash
earthcast-download --location "Antalya" --latitude 36.8969 --longitude 30.7133 \
  --start-date 2015-01-01 --end-date 2025-12-31
~~~

Recreate the training-only analysis, feature table, and chronological partitions:

~~~bash
earthcast-eda \
  --input data/processed/antalya_era5_2015-01-01_2025-12-31.parquet \
  --output-dir reports/eda

earthcast-features \
  --input data/processed/antalya_era5_2015-01-01_2025-12-31.parquet \
  --output data/derived/features_24h.parquet \
  --horizon-hours 24 --overwrite

earthcast-prepare \
  --input data/processed/antalya_era5_2015-01-01_2025-12-31.parquet \
  --output-dir data/prepared \
  --horizon-hours 24 --overwrite

earthcast-validate \
  --input data/prepared/train_24h.parquet --split train
earthcast-validate \
  --input data/prepared/validation_24h.parquet --split validation
earthcast-validate \
  --input data/prepared/test_24h.parquet --split test
~~~

The prepared partitions are training inputs for future modeling. Use these split files rather than the intermediate unsplit feature table when evaluating a model. No global scaling, imputation, or model training is performed.

## EDA

EDA uses only the 2015-2022 training period. The generated analysis describes annual and daily temperature patterns, autocorrelation, precipitation frequency, feature distributions, and weather-variable correlations. The statistics and relationships are descriptive and do not establish causation; see the generated report for the measured values.

Seasonal decomposition uses the classical additive method on monthly mean temperature, with a period of 12 calendar months and a two-sided trend. It is descriptive and restricted to training data.

![Training-period temperature series](reports/eda/figures/01_temperature_time_series.png)

![Monthly temperature distribution](reports/eda/figures/02_monthly_temperature_distribution.png)

![Training-period correlation heatmap](reports/eda/figures/04_correlation_heatmap.png)

The remaining figures and generated summaries are in reports/eda/. See reports/eda/summary.md, findings.json, statistics.csv, and correlations.csv.

## Feature and split artifacts

- Feature definitions, units, availability, and lookback are recorded in reports/features/feature-manifest.json.
- Split counts, bounds, source metadata, and exclusions are recorded in reports/data/split-manifest.json.
- Preparation validation is in reports/data/quality-report.json.
- The largest required historical context is 168 hours. Rolling windows are trailing, right-aligned, and include observations through the forecast origin. Wind direction is represented by sine/cosine components; direction components are zero at calm timestamps.
- Train, validation, and test boundaries apply to both the forecast origin and target timestamp. Historical observations from earlier periods remain available as context at later origins.

## Tests

The test suite covers existing acquisition and source validation behavior plus deterministic feature alignment, UTC handling, target horizons, chronology, split boundaries, and future-data leakage. Run it with pytest.
