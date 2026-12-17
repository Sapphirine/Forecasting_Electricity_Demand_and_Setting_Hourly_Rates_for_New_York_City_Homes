PYTHON ?= python3
# Several inherited publication targets regenerate the same tables.
.NOTPARALLEL:
.DEFAULT_GOAL := replay
.PHONY: replay verify dashboard browser-check ingest scale cpu-replay advanced-check lab links temporal-cpu hedge stream transfer evidence evidence-llm

# CPU_PARENT is an optional existing parent folder for a fresh, non-overwriting run.
CPU_PARENT ?=
CPU_CHECKPOINTS ?=
CPU_RESUME ?=
REPLAY_CHROMIUM ?=
BROWSER_FLAGS = $(if $(REPLAY_CHROMIUM),--browser "$(REPLAY_CHROMIUM)")

# Start from the distributed analysis-ready inputs and the cached MOS source.
replay:
	$(PYTHON) -m src.forecast
	$(PYTHON) -m src.simulate
	$(PYTHON) -m src.settlement_diagnostics
	$(PYTHON) scripts/build_dashboard.py
	$(PYTHON) scripts/build_market_history.py
	$(PYTHON) scripts/build_site_index.py
	$(PYTHON) scripts/report_results.py
	$(MAKE) verify PYTHON="$(PYTHON)"

verify:
	$(PYTHON) -m src.validate_alignment
	$(PYTHON) scripts/check_forecasts.py
	$(PYTHON) scripts/verify_study.py

.PHONY: unit-test pricing-check validation-check validation-replay supplement-check source-check source-replay

# Seven original fields per primary quarter-hour plus original metadata, prices and weather.
source-check:
	$(PYTHON) -m src.primary_sources

source-replay:
	$(PYTHON) -m src.primary_sources --study

# A compact release can refit and settle the complete 100-home comparison
# with the core numerical stack. Other roster sizes here are order checks only.
.PHONY: source-study source-package source-package-check temporal-check
source-study: verify source-replay temporal-check
	$(PYTHON) scripts/gcp_review/source_record.py
	$(PYTHON) -m src.operator_forecast --check
	$(PYTHON) -m src.market_clock --history --check
	$(PYTHON) -m src.market_clock --check
	$(PYTHON) -m src.nested_orders --homes 100
	$(PYTHON) -m src.nested_retail --homes 100 --refit
	$(PYTHON) -m src.balanced_tariff --homes 100
	$(PYTHON) -m src.rate_comparisons --homes 100 --refit
	$(PYTHON) -m src.retail_outcomes --homes 100
	$(PYTHON) -m src.bid_increments
	$(PYTHON) -m src.recovery_bound --homes 100
	$(PYTHON) -m src.tariff_recovery --homes 100
	$(PYTHON) -m src.credit_response --homes 100
	$(PYTHON) -m src.interval_sensitivity

temporal-check:
	$(PYTHON) -m src.paired_years
	$(PYTHON) -m src.refit_schedule

source-package:
	$(PYTHON) scripts/package_source.py

source-package-check:
	$(PYTHON) scripts/package_source.py --replay

unit-test:
	$(PYTHON) -m unittest discover -s tests -v

# Read the price and billing ledgers directly, without a model fit.
pricing-check:
	$(PYTHON) -m src.validation_checks
	$(PYTHON) -m src.bid_increments
	$(PYTHON) -m src.delivered_history
	$(PYTHON) -m src.rate_comparisons
	$(PYTHON) -m src.retail_outcomes
	$(PYTHON) -m src.recovery_bound
	$(PYTHON) -m src.tariff_recovery
	$(PYTHON) -m src.credit_response --homes 100
	$(PYTHON) -m src.interval_sensitivity

supplement-check:
	$(PYTHON) paper-rebuild/analysis/verify.py
	$(PYTHON) paper-rebuild/analysis/tables.py
	$(PYTHON) paper-rebuild/analysis/intervals.py
	$(PYTHON) paper-rebuild/package.py --check

.PHONY: supplement supplement-replay
supplement:
	bash paper-rebuild/manuscript/build.sh
	$(PYTHON) paper-rebuild/package.py

supplement-replay:
	$(PYTHON) scripts/replay_supplement.py

validation-check: unit-test verify pricing-check gcp-check temporal-check
	$(PYTHON) -m src.market_clock --check
	$(PYTHON) -m src.annual_panel
	$(PYTHON) -m src.annual_warehouse
	$(PYTHON) scripts/validation_cloud.py
	$(PYTHON) -m src.systems_validation --matched outputs/validation/matched
	$(PYTHON) -m src.model_audit
	$(PYTHON) -m src.regional_controls --check
	$(PYTHON) -m src.measured_validation
	$(PYTHON) -m src.weather_shapes
	$(PYTHON) -m src.roster_clocks
	$(PYTHON) -m src.citywide_bilevel --device cpu --check
	$(PYTHON) -m src.thermal_responses
	$(PYTHON) -m src.season_tests

# Refit issued schedules and compare them in scratch. The two remote
# thermal optimizations are inputs to a complete trajectory and bill replay.
validation-replay: validation-check
	$(PYTHON) scripts/replay_validation.py

dashboard:
	$(PYTHON) scripts/build_dashboard.py
	$(PYTHON) scripts/build_market_history.py
	$(PYTHON) scripts/build_site_index.py

.PHONY: website website-check links-release release-check release-full rebuild-check
website: dashboard lab links
	$(PYTHON) scripts/package_site.py

website-check:
	$(PYTHON) scripts/check_website.py $(BROWSER_FLAGS)

links-release:
	$(PYTHON) scripts/check_local_links.py --release-docs

release-check:
	$(PYTHON) scripts/check_release.py $(BROWSER_FLAGS)

rebuild-check:
	$(PYTHON) scripts/check_release.py --rebuild $(BROWSER_FLAGS)

release-full:
	$(PYTHON) scripts/check_release.py --full $(BROWSER_FLAGS)

browser-check:
	$(PYTHON) scripts/check_site.py $(BROWSER_FLAGS)
	$(PYTHON) scripts/check_market_history.py $(BROWSER_FLAGS)
	$(PYTHON) scripts/check_dashboard.py $(BROWSER_FLAGS)
	$(PYTHON) scripts/check_lab.py $(BROWSER_FLAGS)
	$(PYTHON) scripts/check_pricing.py $(BROWSER_FLAGS)

# These targets can download source data. Set RAW_FLAGS=--offline with a full cache.
ingest:
	$(PYTHON) -m src.ingest $(RAW_FLAGS)
	$(PYTHON) -m src.market_intervals $(RAW_FLAGS)
	$(PYTHON) -m src.weather_forecast
	$(PYTHON) -m src.weather_alignment
	$(PYTHON) -m src.validate_alignment --write

scale:
	$(PYTHON) -m src.ingest --profiles 1000 --output data/scaling --fetch-only $(RAW_FLAGS)
	$(PYTHON) -m src.benchmark
	$(PYTHON) -m src.benchmark_response

# All advanced CPU workflows plus the primary study, isolated from published measurements.
cpu-replay:
	$(PYTHON) scripts/replay_cpu.py $(if $(CPU_PARENT),--parent "$(CPU_PARENT)") $(BROWSER_FLAGS) \
		$(if $(filter 1 yes,$(CPU_CHECKPOINTS)),--checkpoints) $(if $(CPU_RESUME),--resume "$(CPU_RESUME)")

# Independent verification on the currently bundled results.
advanced-check: gcp-check research-check partition-check housing-check gpu-studies-check
	$(PYTHON) -m src.domain_sensitivities --check
	$(PYTHON) scripts/check_temporal_hedges.py
	$(PYTHON) scripts/check_extensions.py
	$(PYTHON) scripts/check_local_links.py --release-docs

.PHONY: gpu-studies gpu-studies-check
GPU_DEVICE ?= cpu
# Refit the historical forecast, tariff and physical models. Chronos and
# GPU question answering use their archived inference ledgers in both targets.
# Use validation-replay for corrected controls.
gpu-studies:
	$(PYTHON) -m src.dfl_procurement --device "$(GPU_DEVICE)"
	$(PYTHON) -m src.multizone_nyiso --device "$(GPU_DEVICE)"
	$(PYTHON) -m src.tsfm_benchmark --check
	$(PYTHON) -m src.electrification_study --device "$(GPU_DEVICE)"
	$(PYTHON) -m src.physical_thermal_mpc --historical --device "$(GPU_DEVICE)"
	$(PYTHON) scripts/archived_tariff.py citywide --device "$(GPU_DEVICE)"
	$(PYTHON) scripts/archived_tariff.py groups --device "$(GPU_DEVICE)"
	$(PYTHON) scripts/archived_tariff.py groups --ramp-regularized --device "$(GPU_DEVICE)"
	$(PYTHON) -m src.evidence_verifier_benchmark --check

gpu-studies-check:
	$(PYTHON) -m src.dfl_procurement --check
	$(PYTHON) -m src.multizone_nyiso --check
	$(PYTHON) -m src.tsfm_benchmark --check
	$(PYTHON) -m src.electrification_study --check
	$(PYTHON) -m src.physical_thermal_mpc --check --device "$(GPU_DEVICE)"
	$(PYTHON) scripts/archived_tariff.py citywide --check --device "$(GPU_DEVICE)"
	$(PYTHON) scripts/archived_tariff.py groups --check --device "$(GPU_DEVICE)"
	$(PYTHON) scripts/archived_tariff.py groups --ramp-regularized --check
	$(PYTHON) -m src.evidence_verifier_benchmark --check

# Keep the two-device publication run available; choose a different output to retrain.
TEMPORAL_OUT ?= build/temporal-cpu
temporal-cpu:
	$(PYTHON) -m src.temporal --device cpu --output "$(TEMPORAL_OUT)"

hedge:
	$(PYTHON) -m src.hedging

stream:
	$(PYTHON) -m src.stream_replay

transfer:
	$(PYTHON) -m src.cohort_transfer

evidence:
	$(PYTHON) -m src.evidence build
	$(PYTHON) -m src.evidence evaluate

# Downloads and verifies the pinned model, then runs all labeled questions through it.
evidence-llm:
	$(PYTHON) -m src.evidence fetch
	$(PYTHON) -m src.evidence evaluate --llm

lab:
	$(PYTHON) scripts/build_lab.py

links:
	$(PYTHON) scripts/check_local_links.py --release-docs

.PHONY: research-replay research-check
# Rebuild the expanded year, population and literature comparisons from portable inputs.
research-replay:
	$(PYTHON) -m src.multiyear
	$(PYTHON) -m src.citywide
	$(PYTHON) -m src.residential_registry
	$(PYTHON) -m src.station_quantiles
	$(PYTHON) -m src.cooling_exposure
	$(PYTHON) -m src.load_shape
	$(PYTHON) scripts/plot_yearly_savings.py
	$(PYTHON) scripts/build_lab.py
	$(MAKE) research-check PYTHON="$(PYTHON)"

research-check:
	$(PYTHON) -m src.check_multiyear
	$(PYTHON) scripts/check_citywide.py
	$(PYTHON) scripts/check_research.py
	$(PYTHON) -m src.load_shape --check

.PHONY: model-challenge challenge-check
# Refit from the bundled market forecasts, observations and compact residential inputs.
model-challenge:
	$(PYTHON) -m src.zone_contest
	$(PYTHON) -m src.zone_contest_diagnostics
	$(PYTHON) -m src.residential_contest
	$(PYTHON) -m src.residential_datacheck
	$(PYTHON) -m src.purchase_contest
	$(PYTHON) -m src.tariff_contest
	$(PYTHON) -m src.citywide_tariff_contest
	$(PYTHON) -m src.registry_contest
	$(PYTHON) -m src.zone_neural --device cpu
	$(PYTHON) scripts/operational_comparisons.py
	$(PYTHON) scripts/plot_model_comparisons.py
	$(PYTHON) scripts/build_lab.py
	$(MAKE) challenge-check PYTHON="$(PYTHON)"

challenge-check:
	$(PYTHON) -m src.zone_neural --check
	$(PYTHON) -m src.registry_contest --check
	$(PYTHON) -m src.upgrade_weather_audit
	$(PYTHON) -m src.check_zone_contest
	$(PYTHON) -m src.check_residential_contest
	$(PYTHON) -m src.operator_forecast --check
	$(PYTHON) -m src.market_clock --history --check
	$(PYTHON) scripts/check_model_choices.py --from-raw
	$(PYTHON) -m src.citywide_tariff_contest --check

.PHONY: report-check
# Local report layout checks using PyMuPDF from requirements/publication.txt.
.PHONY: materials-check video-check
video-check:
	$(PYTHON) scripts/check_video.py

materials-check: video-check
	$(PYTHON) scripts/check_report.py

report-check:
	$(PYTHON) scripts/check_report.py --report-only

TECTONIC ?= $(if $(wildcard .local-tools/bin/tectonic),.local-tools/bin/tectonic,tectonic)
TECTONIC_FLAGS ?=
.PHONY: report package domain-sensitivities partition-audit partition-scale partition-check
# Rebuild the browser content before capturing the printed bill comparison.
report: housing-results gcp-check dashboard
	$(PYTHON) scripts/report_validation.py
	$(PYTHON) scripts/report_results.py
	$(PYTHON) scripts/report_system.py --capture $(BROWSER_FLAGS)
	$(PYTHON) scripts/report_comparisons.py
	$(PYTHON) scripts/report_gcp.py
	TECTONIC="$(TECTONIC)" bash scripts/build_report.sh $(TECTONIC_FLAGS)
	$(MAKE) report-check PYTHON="$(PYTHON)"

package: slides report dashboard housing-publication lab video-check links-release website
	$(PYTHON) scripts/package_project.py
	$(PYTHON) scripts/check_report.py --archive deliverables/nyc-electricity-project.zip
	$(PYTHON) scripts/package_source.py

domain-sensitivities:
	$(PYTHON) -m src.domain_sensitivities
	$(PYTHON) -m src.domain_sensitivities --check

partition-audit:
	$(PYTHON) -m src.panel_audit

# With the full annual profile cache, set PARTITION_FLAGS=--annual-cache.
PARTITION_OUT ?= build/partition-benchmark
partition-scale:
	$(PYTHON) -m src.partition_benchmark --output "$(PARTITION_OUT)" $(PARTITION_FLAGS)
	$(PYTHON) -m src.spark_household_groups --output "$(PARTITION_OUT)"

partition-check:
	$(PYTHON) -m src.panel_crossover --check
	$(PYTHON) -m src.panel_audit --check
	$(PYTHON) -m src.partition_benchmark --check
	$(PYTHON) -m src.spark_household_groups --check --refit

.PHONY: housing-replay housing-check housing-publication housing-results slides
HOUSING_DEVICE ?= cpu
.PHONY: mfred-hierarchy mfred-hierarchy-check
mfred-hierarchy:
	$(PYTHON) -m src.mfred_hierarchy --device "$(HOUSING_DEVICE)"
	$(PYTHON) -m src.residential_contest --weather-uncertainty

mfred-hierarchy-check:
	$(PYTHON) -m src.mfred_hierarchy --check
	$(PYTHON) -m src.residential_contest --check-weather-uncertainty

housing-replay:
	$(PYTHON) -m src.mfred
	$(PYTHON) -m src.mfred_refits
	$(PYTHON) -m src.losalamos
	$(PYTHON) -m src.losalamos_weather
	$(PYTHON) -m src.registry_forward
	$(PYTHON) -m src.household_neural --device "$(HOUSING_DEVICE)"
	$(PYTHON) -m src.housing_sampling --device "$(HOUSING_DEVICE)"
	$(PYTHON) -m src.roster_settlement
	$(MAKE) housing-publication PYTHON="$(PYTHON)"
	$(MAKE) housing-check PYTHON="$(PYTHON)"

housing-check:
	$(PYTHON) -m src.mfred_refits --check
	$(PYTHON) -m src.losalamos_weather --check
	$(PYTHON) -m src.roster_settlement --check
	$(PYTHON) -m src.mfred --check
	$(PYTHON) -m src.losalamos --check
	$(PYTHON) -m src.registry_forward --check
	$(PYTHON) -m src.household_neural --check
	$(PYTHON) -m src.housing_sampling --check
	$(PYTHON) -m src.evidence_housing --check
	$(PYTHON) -m src.evidence_interactive --check

housing-results:
	$(PYTHON) scripts/publish_housing.py

housing-publication: housing-results
	$(PYTHON) -m src.evidence_housing
	$(PYTHON) -m src.evidence_interactive

slides: housing-results
	$(PYTHON) presentation/build_slides.py

.PHONY: tsfm-crossover tsfm-crossover-check gpu-system-benchmark gpu-system-benchmark-check
tsfm-crossover:
	$(PYTHON) -m src.tsfm_benchmark --device cuda

tsfm-crossover-check:
	$(PYTHON) -m src.tsfm_benchmark --check

gpu-system-benchmark:
	$(PYTHON) -m src.gpu_system_benchmark

gpu-system-benchmark-check:
	$(PYTHON) -m src.gpu_system_benchmark --check

# Offline verification of the four archived A100 experiments. No cloud credentials needed.
.PHONY: gcp-check gcp-replay gcp-thermal-check
gcp-check:
	$(PYTHON) scripts/gcp_review/source_record.py
	$(PYTHON) scripts/gcp_review/verify.py

gcp-thermal-check:
	mkdir -p build/gcp_review
	PYTHONPATH=. $(PYTHON) scripts/gcp_review/check_anchor.py --output build/gcp_review/anchor_checks.json
	$(PYTHON) scripts/gcp_review/midnight.py --scenario cooling --output outputs/gcp_review/thermal --check
	$(PYTHON) scripts/gcp_review/midnight.py --scenario upgrade12 --output outputs/gcp_review/thermal --check

gcp-replay: gcp-check gcp-thermal-check
	$(PYTHON) scripts/gcp_review/replay.py
	PYTHONPATH=. $(PYTHON) scripts/gcp_review/thermal_replay.py --device cpu
	PYTHONPATH=. $(PYTHON) scripts/gcp_review/manhattan.py
	PYTHONPATH=. $(PYTHON) scripts/gcp_review/settlement_check.py
	$(PYTHON) scripts/gcp_review/audit_zone_dfl.py
	$(PYTHON) scripts/gcp_review/compare.py
