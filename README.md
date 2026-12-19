# Forecasting Electricity Demand and Setting Hourly Rates for New York City Homes

Calvin Chou, Rayna Liu and Grace Yao · Columbia University · EECS E6893 Big Data Analytics · Fall 2026 · Project 202612-17

[Open the live dashboard](https://calvinchou.com/nyc-electricity/dashboard/index.html) · [Watch the demo](https://www.youtube.com/watch?v=Ij6jFgcuDzg) · [Final report](https://www.graphen.ai/course/bigdata/reports/202612-17.pdf) · [Slides (PDF)](https://www.graphen.ai/course/bigdata/slides/202612-17.pdf) · [Slides (PowerPoint)](https://www.graphen.ai/course/bigdata/pptslides/202612-17.pptx)

The links above open the final course submissions. The report and slides in `deliverables/` are earlier versions.

[Try the guided demo](https://calvinchou.com/nyc-electricity/dashboard/tour.html) to compare orders for 100 simulated homes. Switch from sharing a larger order to buying separately, then change the monthly bill limit to see how many bills receive credits.

## Forecast results

[Cross-year study and replay](docs/paired-years.md) · [Result tables](outputs/validation/paired_years/)

A supplier estimates tomorrow’s demand before it buys power. We trained our models on simulated electricity use in 2012 and tested them on the same homes from January 8 through December 31, 2018. Adding weather forecasts reduced the average hourly error in both groups. The study then used actual Zone J prices to estimate how much of the resulting savings came from the purchase and how much came from households changing their appliance use.

| Forecast test | Without issued weather | With issued weather |
|---|---:|---:|
| First 250 simulated homes, 2012 fit and 2018 test | 17.14 kWh | 9.80 kWh |
| Second 250 simulated homes, 2012 fit and 2018 test | 16.64 kWh | 9.97 kWh |
| 390 metered Manhattan apartments, 2022 test | 12.05 kWh | 9.24 kWh |

The values are hourly mean absolute errors. The simulated groups share the same test weather and market prices. In the longer replay for the first group, the fractional morning purchase saved $496.58. Changing modeled appliance demand contributed less than ten cents under either earlier reference rate. With stand-alone whole-megawatt bids, both purchase forecasts rounded to zero.

The detailed tariff study follows 100 simulated homes from July through December 2018. It compares peak demand, energy costs and household credits under the same purchase. That study and the longer simulation both use modeled responses to rates.

## Run the offline tests

Use Python 3.13 on Linux or WSL. From the repository root, install the core packages and run the 12 tests below. They use small fixtures to check ingestion, time alignment, peak calculations and recovery from saved checkpoints.

```bash
python3.13 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m unittest tests.test_ingest tests.test_intervals tests.test_outcomes tests.test_cpu_checkpoint
```

## Rebuild the reference study

The following commands download the original 100-home study inputs from the publishers, align them to physical hours, fit the reference forecasts and simulate household bills. They require network access and several hundred megabytes of storage. Use a fresh checkout. The [source inventory](data/processed/source_manifest.csv) and [interval inventory](data/processed/interval_sources.csv) record the source URLs, retrieval dates and checksums. A changed source can cause a checksum check to stop the rebuild.

```bash
python -m src.ingest
python -m src.market_intervals
python -m src.weather_forecast
python -m src.validate_alignment --write
python -m src.forecast
python -m src.simulate
```

The forecasts and original policy results go to `outputs/forecast/` and `outputs/policy/`. These commands cover the reference study. The later matched comparisons, measured-meter checks and scale experiments use additional inputs.

## Explore the implementation

| Component | Source |
| --- | --- |
| Forecast availability | [Weather releases](src/weather_forecast.py), [market clock](src/market_clock.py) |
| Order comparisons | [Order models](src/nested_orders.py), [whole-megawatt increments](src/bid_increments.py) |
| Bills and supplier costs | [Pricing and settlement](src/pricing.py), [recovery bound](src/recovery_bound.py), [break-even rates](src/tariff_recovery.py) |
| Revisions and replay recovery | [Event journal](src/stream_journal.py), [recovery](src/stream_replay.py) |
| Additional experiments and dashboard | [Notebooks](colab_plus/), [scripts](scripts/), [dashboard source](dashboard/) |

This repository contains the implementation, tests, paper and printed results. The course archives also contain the prepared inputs, extended model outputs, cloud receipts and generated dashboard tables. Those files are needed for the full test suite, publication targets and interactive replay. The lists in [scripts](scripts/) describe those archives. Cloud scripts use `REPLACE_` placeholders in place of account and project identifiers. The offline tests and reference study run locally without cloud credentials.

## Sources and licenses

The [MIT license](LICENSE) applies to the project software. Third-party assets retain their own terms. See the [D3 notice](dashboard/vendor/d3-LICENSE.txt), [Source Sans 3 license](dashboard/assets/OFL.txt) and [photograph and font credits](dashboard/assets/CREDITS.txt).

The reference study uses [ResStock](https://doi.org/10.25984/1876417) from NREL and DOE, [NYISO market data](https://mis.nyiso.com/public/menu.htm), [NOAA station observations](https://www.ncei.noaa.gov/products/land-based-station/integrated-surface-database) and archived GFS forecasts from the [Iowa Environmental Mesonet](https://mesonet.agron.iastate.edu/). Each provider's terms apply to its data.
