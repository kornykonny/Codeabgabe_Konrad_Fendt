# Electricity price quantile regressions and replication

This package reproduces the numbered tables and figures in the seminar paper. It includes the frozen inputs, the analysis code, the original study's bootstrap checkpoints, and the finished exports.

## Run the analysis

Extract the entire archive and open a terminal in the extracted directory. The reference environment is Python 3.12.11 on Linux with the Latin Modern and DejaVu fonts available. Install the pinned dependencies once in your Python environment, venv or dev-container.

```sh
python -m pip install -r requirements.txt
python -m seminararbeit reproduce
```

The analysis runs no API token. It checks the bundled files against their SHA-256 manifest, decodes the XML, rebuilds the estimation samples, refits the point estimates, and evaluates the bootstrap checkpoints. It uses the original order of the first 1,000 draws for checkpoints with additional draws. Use `--workers 1` to run with one worker. Intermediate calculation files are written under `analyse/` and `befunde/`.

The default figure format is SVG. To export another copy in PDF after a completed run, use `python -m seminararbeit export --figure-format pdf`. To recreate SVG figures and CSV tables from the completed run, use `python -m seminararbeit export`.

## Input data

- `daten/roh/` contains the ENTSO-E day-ahead price and forecast XML for DE-LU and DE-AT-LU, additional ENTSO-E files for specific data gaps, and an inventory of the ENTSO-E data files and their checksums.
- `daten/historische_prognosen/` contains the German forecast XML and the manifest used for the historical reconstruction.
- `daten/fred/` contains the frozen Henry Hub (`DHHNGSP`) and USD-per-EUR (`DEXUSEU`) series, their source records, and the calendar convention used in the gas-price sensitivity check.
- `daten/erneuerbare_de_jahreswerte.json` contains the annual German capacity, generation, and weather observations from the AGEE-Stat time series and the UBA annual report. The UBA report gives the DWD weather series.
- `analyse/` contains the frozen block starts and fitted bootstrap coefficients, paired with their provenance and design fingerprints. The published historical coefficients come from Tables 4 and 6 of Maciejowska (2020).

The XML files store the ENTSO-E observations. The two central JSON manifests record sources, file checksums and coverage. The ENTSO-E inventory also lists the original per-response metadata. `daten/study_snapshot.json` lists the exact files included here.

## Tables

Lower and upper confidence limits appear in separate columns. `outputs/tables/notes.md` gives the additional sample counts and statistics from the table notes.

| Table | CSV filename |
| --- | --- |
| 1 | `table_1_annual_market.csv` |
| 2 | `table_2_estimation_samples.csv` |
| 3 | `table_3_period_contrasts.csv` |
| 4 | `table_4_robustness_summary.csv` |
| A.1 | `table_A1_price_moments.csv` |
| A.2 | `table_A2_load_groups.csv` |
| A.3 | `table_A3_historical_forecast_means.csv` |
| A.4 | `table_A4_matched_peak_offpeak.csv` |
| A.5 | `table_A5_renewable_energy_and_weather.csv` |
| B.1 | `table_B1_within_period_median.csv` |
| B.2 | `table_B2_within_period_spread.csv` |
| B.3 | `table_B3_window_contrasts.csv` |
| B.4 | `table_B4_historical_median.csv` |
| B.5 | `table_B5_historical_spread.csv` |
| B.6 | `table_B6_wind_period_sensitivity.csv` |
| B.7 | `table_B7_solar_period_sensitivity.csv` |
| B.8 | `table_B8_window_sensitivity.csv` |
| B.9 | `table_B9_sensitivity_without_q4_2021.csv` |

## Figures

The SVGs in `outputs/figures/` match the figure numbering in the manuscript.

| Figure | SVG filename |
| --- | --- |
| 1 | `merit_order_mechanisms.svg` |
| 2 | `market_chronology.svg` |
| 3 | `market_hourly_profiles.svg` |
| 4 | `market_negative_prices.svg` |
| 5 | `median_period_contrasts.svg` |
| 6 | `spread_contrasts.svg` |
| A.1 | `renewable_capacity_generation_weather.svg` |
