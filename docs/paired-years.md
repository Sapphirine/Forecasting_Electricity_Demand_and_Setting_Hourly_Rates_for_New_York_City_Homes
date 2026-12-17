# Orders and appliance response across the 2018 seasons

Weather reduced hourly forecast error in every scored month for two groups of 250 simulated New York City homes. The supplier still paid more for the weather order in February in both groups and in December in the second group. Both groups experienced the same 2018 weather and wholesale prices. This retrospective comparison tests a change of dwellings within one test year.

## Forecasts and purchase costs

| Simulation and comparison | 2018 delivery dates | History MAE (kWh) | Weather MAE (kWh) | Order saving | Months with lower cost |
|---|---|---:|---:|---:|---:|
| Original 100 homes | July 1–December 31 | 10.954 | 5.848 | $125.35 | 6 of 6 |
| Same 100 homes with recent observations in both forecasts | July 1–December 31 | 10.963 | 6.560 | $110.78 | 4 of 6 |
| First 250 homes | January 8–December 31 | 17.136 | 9.800 | $496.58 | 11 of 12 |
| Next 250 homes | January 8–December 31 | 16.644 | 9.968 | $440.66 | 10 of 12 |

Mean absolute error (MAE) measures the portfolio error per hour. Order savings hold delivered demand fixed. August and September accounted for $107.14 of the original $125.35, or 85.5%. When both forecasts used recent observations, adding issued guidance increased purchase costs in July and December. [Forecast totals](../outputs/validation/paired_years/forecast_summary.csv) · [Monthly scores](../outputs/validation/paired_years/monthly_scores.csv)

The 100-home experiment uses ResStock 2024.2 and weekly 2018 ridge refits. For the longer test we matched occupied dwelling models across the 2012 and 2018 weather runs of ResStock 2025.1. We used a fixed hash of each model ID to select the first 250 eligible models and the next 250. The two groups share no model IDs. ResStock resamples dwellings between releases, so the longer test uses different portfolios from the original study. [ResStock model and time conventions](https://natlabrockies.github.io/ResStock.github.io/docs/FAQ.html) · [Source data](https://doi.org/10.25984/1876417)

For the first 250 homes, both ridge models selected penalty 300 on 2012 validation data. We kept that penalty for the second group and estimated its coefficients from its own 2012 loads. Each fit used 8,592 eligible hours. The 2012 simulation includes February 29 and ends December 30. We restarted load history on January 1, 2018 and began scoring after seven days. Coefficients stayed fixed. Each forecast used the original simulated load history, with no feedback from appliance scheduling.

The history model uses calendar terms and recent loads. The weather model adds temperature and dew point from [archived LaGuardia guidance](https://mesonet.agron.iastate.edu/mos/). We allowed six hours after the forecast cycle began. The morning order precedes the day-ahead price release and the afternoon tariff follows it. We used 04:00 and 16:00 New York time on the previous day. Archived file modification times in fixed Eastern Standard Time approximate the release times. They cannot establish when a trader received a price.

The supplier pays the day-ahead price for its order and the real-time price for the signed difference between delivery and the order. A positive saving means that weather lowered the supplier's energy cost. Both 250-home portfolios require fractional allocations inside a larger order. The largest hourly order was 0.339 MW. Rounding either portfolio's orders to whole megawatts eliminates the purchase difference.

## Tariff sensitivity on the first 250 homes

The original appliance rule lets participating homes move up to 75% of washer, dryer and dishwasher energy by up to three hours within a day. The model assigns participation to 151 of the 250 homes. We estimated household shares, receiving limits and hourly price spreads from January 1 through June 29, 2012. We calibrated nine candidate tariffs on May 1 through June 29, 2012 for each price reference.

| Reference price | Flat rate (¢/kWh) | Flat fallback days per endpoint | Order saving | Saving from changed delivery | Combined saving |
|---|---:|---:|---:|---:|---:|
| 120% of the load-weighted day-ahead mean in the 60 calibration days | 4.85113 | 47 | $496.58 | −$0.044 | $496.53 |
| 120% of the unweighted July–December 2017 day-ahead mean | 3.92349 | 123 | $496.58 | $0.078 | $496.65 |

Each endpoint uses the same model for the morning order and the afternoon demand estimate. We also crossed the models to separate the effect of the order on the supplier's margin screen from the effect of changing the afternoon estimate. The [daily ledger](../outputs/validation/paired_years/retail_daily.csv) gives both components in dollars. The [period totals](../outputs/validation/paired_years/retail_summary.csv) use unrounded amounts and split the 358 days at July 1. This simulation measures energy costs. It cannot establish actual customer response or monthly bill changes.

The 95% intervals for savings from changed delivery were −$0.50 to $0.53 and −$0.21 to $0.36 with 28-day blocks. Both include zero. For order savings the corresponding intervals were $176.66 to $927.64 in the first group and $152.13 to $823.16 in the second. These are within-year intervals conditional on the fitted models. The calculation draws 4,000 samples of consecutive 7-, 14- or 28-day blocks without wrapping across the year boundary. It preserves the 23- and 25-hour days and weights forecast errors by the sampled hours. [Order and error intervals](../outputs/validation/paired_years/block_sensitivity.csv) · [Tariff intervals](../outputs/validation/paired_years/retail_intervals.csv)

## Reproduce the comparison

Use Python 3.13 and the core packages in `requirements.txt` from the project root. The public source includes the six CSVs. This first command reconciles monthly and daily totals, computes the tariff intervals from the saved daily changes and checks the scheduling calculation on days of all three lengths.

```bash
python -m unittest discover -s tests -p test_paired_years.py -v
```

Both course archives include the portable inputs for the next two commands. The first refits the four 100-home forecasts and both 250-home pairs, repeats the tariff calibration and settles all four order and price combinations for both references. It compares the six tables without changing them. The second writes fresh tables and hourly ledgers to a separate folder.

```bash
python -m src.paired_years
python -m src.paired_years --output build/paired-years
```

The compact file `data/multiyear/paired_retail.npz` contains the first group's model IDs, 2012 household shares, receiving limits, hourly spreads, reference rate, centered day-ahead prices and simulated 2018 appliance loads. The replay adds the fixed part of demand after scheduling each home's appliances. The 2017 reference uses the same single-precision market panel as the original tariff comparison. The remaining inputs are the existing aggregate residential loads, weather and price panels, market clocks and 100-home orders.

## Check the original sources

The optional source audit needs about 3.4 GB of original files. From a course archive, `python -m src.paired_years --fetch` downloads missing files to `data/raw` and checks their sizes and SHA-256 hashes. With that cache, run the same check offline.

```bash
python -m src.paired_years --raw
```

The audit checks 500 building-year files for the first group, two state metadata files, two airport forecast extracts and 42 monthly price archives. These cover both [day-ahead](https://mis.nyiso.com/public/P-2Alist.htm) and [real-time](https://mis.nyiso.com/public/P-4Alist.htm) Zone J prices in January–June 2012 and all of 2018, plus day-ahead prices in July–December 2017. The [2012 manifest](../data/multiyear/prices_2012_sources.csv) supplements the market, weather and residential manifests in `data/multiyear`. The audit rebuilds the compact projection and checks both cohorts' selection against the state files. To save the projection and ledgers in a scratch folder, add `--output build/paired-originals`.

The second group's aggregate hourly loads come from `data/residential_replication/hourly.parquet`. Its 500 upstream profiles are separate from this audit. To rebuild that input, use `python -m src.residential_replication_data` in a working copy with the two state metadata files and network access. It checks the quarter-hour energy hashes against `data/residential_replication/sources.csv` and replaces the derived files in that copy.

## Weekly and monthly refits

Run `python -m src.refit_schedule` to refit the 100-home forecasts once per
calendar month and compare them with the saved Sunday refits. Both models keep
the tree family and 31-leaf setting selected before July. The test holds
delivery dates, loads and prices fixed. Only the scheduled refit dates change.
Weather saved $125.09 with weekly refits and $70.08 with monthly refits.
[Refit comparison](../outputs/validation/paired_years/refit_schedule.csv)
