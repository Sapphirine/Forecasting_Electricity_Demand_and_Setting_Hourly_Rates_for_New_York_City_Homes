# NYC Electricity Grid Pricing

Calvin Chou, Rayna Liu and Grace Yao · Columbia University · EECS E6893 Big Data Analytics · Fall 2026 · Project 202612-17

We measure how weather forecasts affect two decisions for an electricity supplier. The supplier orders power in the morning and posts a price schedule for households in the afternoon. We replay each decision with and without forecasts issued by that time. We use hourly wholesale prices for New York City, simulated appliance demand and historical weather.

For 100 modeled homes in the second half of 2018, changing the morning order saved $125.35 when the supplier could allocate a fraction of a larger trade. Changing the afternoon price saved less than a cent more. A standalone order rounded to whole megawatts lost that advantage. In a separate experiment, the supplier could shift laundry and dishwashing to cheaper hours, yet wholesale costs still exceeded what the reference household rate could cover. These results describe simulated behavior.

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

This repository contains the implementation and tests. The course archives also contain prepared data, model outputs, cloud receipts and generated dashboard tables. Those files are needed for the full test suite, publication targets and interactive replay. The lists in [scripts](scripts/) describe those archives. Cloud scripts use `REPLACE_` placeholders in place of account and project identifiers. The offline tests and reference study run locally without cloud credentials.

## Sources and licenses

The [MIT license](LICENSE) applies to the project software. Third-party assets retain their own terms. See the [D3 notice](dashboard/vendor/d3-LICENSE.txt), [Source Sans 3 license](dashboard/assets/OFL.txt) and [photograph and font credits](dashboard/assets/CREDITS.txt).

The reference study uses [ResStock](https://doi.org/10.25984/1876417) from NREL and DOE, [NYISO market data](https://mis.nyiso.com/public/menu.htm), [NOAA station observations](https://www.ncei.noaa.gov/products/land-based-station/integrated-surface-database) and archived GFS forecasts from the [Iowa Environmental Mesonet](https://mesonet.agron.iastate.edu/). Each provider's terms apply to its data.
