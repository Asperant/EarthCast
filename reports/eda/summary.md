# EarthCast Training-Period EDA

## Scope

- ERA5 reanalysis, UTC, 2015-01-01T00:00:00+00:00 to 2022-12-31T23:00:00+00:00.
- 70,128 hourly training records and 10 meteorological variables.
- Statistics, correlations, and feature decisions use the training period only.
- This is retrospective reanalysis, not an operational forecast or station observation.

## Temperature

- Mean 20.43 °C; median 19.70 °C; standard deviation 8.51 °C.
- Observed range -2.00 to 44.10 °C.
- Warmest and coldest mean months: 7 and 1.
- Mean temperature peaks at 12:00 UTC and is lowest at 02:00 UTC.
- Descriptive annual-mean linear slope: 0.132 °C/year.

## Temperature correlations

Pearson correlations are descriptive; wind direction is represented by sine and cosine components.

- dew point 2m: r = 0.649
- pressure msl: r = -0.629
- surface pressure: r = -0.611
- relative humidity 2m: r = -0.604
- shortwave radiation: r = 0.549

## Temporal dependence

- Temperature autocorrelation: 1 h = 0.990; 24 h = 0.970; 168 h = 0.906.
- Decomposition: Classical additive seasonal_decompose on monthly mean temperature, period 12 calendar months, two-sided trend. It uses training data only.

## Precipitation

- Wet hours (> 0 mm): 13.2%; dry hours: 86.8%.
- Mean during wet hours: 0.87 mm; largest hourly amount: 13.00 mm.

## Limitations

- ERA5 is a gridded reanalysis product, not an Antalya station observation.
- One 0.25-degree grid cell cannot represent all local elevation, coastline, or urban effects.
- EDA and feature choices are restricted to the 2015-2022 training period.
- Associations are descriptive and do not establish causation.

## Artifacts

See statistics.csv, correlations.csv, the temporal profile CSV files, findings.json, and figures/.
