"""Recompute the scientific and dashboard workflows in a fresh portable CPU-only checkout."""
import argparse
from importlib.metadata import version
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
from urllib.request import Request, urlopen
from urllib.parse import urlsplit
import time
from pathlib import Path

import numpy as np
import pandas as pd

if __package__:
    from . import cpu_checkpoint
else:
    import cpu_checkpoint

ROOT = Path(__file__).resolve().parents[1]
if not __debug__:
    raise RuntimeError("A replay requires Python validation assertions. Remove -O and PYTHONOPTIMIZE.")
# Only these precomputed files cross into the new outputs/ tree.
INPUTS = {
    'outputs/validation': 'Supplemental pricing controls and measurements for the viewer only. Refit separately with make validation-replay.',
    'outputs/gcp_review': 'Frozen A100 forecasts, purchasing signals, controls, thermal rates and publication checks',
    'outputs/policy/quarterhour_inputs.parquet': 'Quarter-hour source energy, eligible energy and integrated dispatch price',
    'outputs/transfer/test_inputs.npz': 'Lossless holdout energy and pre-test household features',
    'outputs/forecast/scaling.csv': 'Bundled raw-profile pandas/Spark system timing, referenced by the evidence viewer',
    'outputs/zone_neural/hardware.csv': 'Published CPU/CUDA timing and device comparison, referenced by the evidence viewer',
    'outputs/evidence/original': 'Historical Qwen comparison on the original evidence catalog',
    'outputs/partition_benchmark/crossover.csv': 'Published nested-cohort pandas/PyArrow and Spark[8] crossover measurements',
    'outputs/partition_benchmark/run.json': 'Published annual cached-panel staging scope and machine configuration',
    'outputs/partition_benchmark/sessions.csv': 'Published Spark session startup and memory measurements',
    'outputs/partition_benchmark/summary.csv': 'Published annual pandas/PyArrow and Spark local benchmark summaries',
    'outputs/partition_benchmark/trials.csv': 'Published annual pandas/PyArrow and Spark query timings and scan counts',
    'outputs/partition_benchmark/mllib_groups.csv': 'Reference cluster assignments and features for the independent Spark fit',
    'outputs/evidence/questions.csv': 'Bundled optional Qwen-versus-TF-IDF question-level comparison, linked in the viewer',
    'outputs/evidence/evaluation.json': 'Bundled optional Qwen model evaluation and measured latency',
    'outputs/multizone_nyiso/stgat_dfl_johnsons_su_cvar': 'Frozen Colab L4 network weights, validation trajectories, hourly schedules and paired bootstrap targets for CPU replay',
    'outputs/tsfm': 'Frozen multiscale Chronos forecasts and validation, calibration and full-tuning receipts',
    'outputs/mfred_hierarchy': 'Frozen group forecasts, fitted weights and validation residuals for independent CPU reconciliation, scaling and weather checks',
    'outputs/tariff_economics/citywide_mllib.csv': 'Independent Spark MLlib fits to be reproduced on the bundled development panel',
    'outputs/tariff_economics/ramp_regularized': 'Frozen L4 tariff optimization, validation and daily postings for independent CPU LP settlement',
    'outputs/gpu_benchmark': 'Measured Arrow, Spark, CUDA and NumPy benchmark trials and replay ledgers',
    'outputs/thermal_bilevel': 'Vertex thermal tariff postings and trajectories for independent CPU reconstruction of both portfolios',
    'outputs/evidence/gpu_verifier': 'Measured BGE and Qwen GPU predictions, candidate scores and hardware receipt for offline verification',
}
# The scientific comparison uses the CPU columns only. The publication's
# original machine timings are copied only when the viewer references those measurements.
STEPS = [
    ['-m','src.weather_forecast'], ['-m','src.validate_alignment'], ['-m','src.forecast'], ['-m','src.simulate'],
    ['-m','src.settlement_diagnostics'], ['scripts/check_forecasts.py'], ['scripts/verify_study.py'],
    ['-m','src.temporal','--device','cpu'], ['-m','src.hedging'], ['scripts/check_temporal_hedges.py'],
    ['-m','src.stream_replay'], ['-m','src.cohort_transfer'], ['scripts/check_extensions.py'],
    ['-m','src.multiyear'], ['-m','src.check_multiyear'], ['-m','src.citywide'], ['scripts/check_citywide.py'],
    ['-m','src.residential_registry'], ['-m','src.registry_contest'], ['-m','src.registry_contest','--check'],
    ['-m','src.station_quantiles'], ['-m','src.cooling_exposure'],
    ['-m','src.load_shape'], ['-m','src.load_shape','--check'], ['scripts/check_research.py'],
    ['-m','src.zone_contest'], ['-m','src.zone_contest_diagnostics'], ['-m','src.check_zone_contest'],
    ['-m','src.residential_contest'], ['-m','src.residential_datacheck'], ['-m','src.check_residential_contest'],
    ['-m','src.residential_contest','--weather-uncertainty'], ['-m','src.residential_contest','--check-weather-uncertainty'],
    ['-m','src.upgrade_weather_audit'], ['-m','src.purchase_contest'],
    ['-m','src.zone_neural','--device','cpu'], ['-m','src.zone_neural','--check'], ['-m','src.tariff_contest'],
    ['-m','src.citywide_tariff_contest'], ['-m','src.citywide_tariff_contest','--check'],
    ['scripts/operational_comparisons.py'], ['scripts/plot_model_comparisons.py'], ['scripts/check_model_choices.py'],
    ['-m','src.domain_sensitivities'], ['-m','src.domain_sensitivities','--check'],
    ['-m','src.panel_audit'], ['-m','src.panel_audit','--check'],
    ['-m','src.panel_audit','--citywide-reference'], ['-m','src.partition_benchmark','--check'],
    ['-m','src.spark_household_groups','--check','--refit'], ['-m','src.panel_crossover','--check'],
    ['-m', 'src.mfred'], ['-m', 'src.mfred', '--check'], ['-m', 'src.mfred_refits'], ['-m', 'src.mfred_refits','--check'],
    ['-m', 'src.mfred_hierarchy', '--check', '--device', 'cpu'],
    ['-m', 'src.losalamos'], ['-m', 'src.losalamos', '--check'], ['-m', 'src.losalamos_weather'], ['-m', 'src.losalamos_weather','--check'],
    ['-m', 'src.registry_forward'], ['-m', 'src.registry_forward', '--check'],
    ['-m', 'src.household_neural', '--device', 'cpu'], ['-m', 'src.household_neural', '--check'],
    ['-m', 'src.housing_sampling', '--device', 'cpu'], ['-m', 'src.housing_sampling', '--check'],
    ['-m', 'src.roster_settlement'], ['-m', 'src.roster_settlement', '--check'],
    ['-m', 'src.dfl_procurement', '--device', 'cpu'], ['-m', 'src.dfl_procurement', '--check'],
    ['-m', 'src.multizone_nyiso', '--device', 'cpu'], ['-m', 'src.multizone_nyiso', '--check'],
    ['-m', 'src.multizone_nyiso', '--decision-focused', '--check'],
    ['-m', 'src.quanto_decomposition', '--check'],
    ['-m', 'src.tsfm_benchmark', '--check'], ['-m', 'src.gpu_system_benchmark', '--check'],
    ['-m', 'src.electrification_study', '--device', 'cpu'], ['-m', 'src.electrification_study', '--check'],
    ['-m', 'src.physical_thermal_mpc', '--historical', '--device', 'cpu'], ['-m', 'src.physical_thermal_mpc', '--check', '--device', 'cpu'],
    ['-m', 'src.tariff_inputs', '--check'], ['-m', 'src.tariff_followers', '--check', '--device', 'cpu'],
    ['scripts/archived_tariff.py', 'citywide', '--device', 'cpu'], ['scripts/archived_tariff.py', 'citywide', '--check', '--device', 'cpu'],
    ['scripts/archived_tariff.py', 'groups', '--device', 'cpu'], ['scripts/archived_tariff.py', 'groups', '--check', '--device', 'cpu'],
    ['scripts/archived_tariff.py', 'groups', '--ramp-regularized', '--device', 'cpu', '--check'],
    ['-m', 'src.spark_household_groups', '--citywide', '--check', '--output', 'outputs/tariff_economics'],
    ['-m', 'src.thermal_bilevel_source_audit', '--check'],
    ['-m', 'src.thermal_bilevel', '--scenario', 'cooling', '--check'],
    ['-m', 'src.thermal_bilevel', '--scenario', 'upgrade12', '--check'],
    ['-m', 'src.thermal_bilevel_ledgers', '--scenario', 'cooling'],
    ['-m', 'src.thermal_bilevel_ledgers', '--scenario', 'upgrade12'],
    ['-m','src.evidence','build'], ['-m','src.evidence','evaluate'], ['-m','src.evidence_housing'], ['-m','src.evidence_interactive'],
    ['-m', 'src.evidence_housing', '--check'], ['-m', 'src.evidence_interactive', '--check'],
    ['-m', 'src.evidence_verifier_benchmark', '--check', '--snapshot-only'], ['scripts/publish_housing.py'],
    ['scripts/gcp_review/verify.py'], ['scripts/build_dashboard.py'], ['scripts/build_lab.py'],
    ['scripts/build_market_history.py'], ['scripts/build_site_index.py'], ['scripts/check_local_links.py'],
]


def copy_item(root, relative):
    src,dst=ROOT/relative,root/relative
    dst.parent.mkdir(parents=True,exist_ok=True)
    if src.is_dir():
        shutil.copytree(src,dst,ignore=shutil.ignore_patterns('__pycache__','*.pyc'))
    else:
        shutil.copy2(src,dst)


def compare_wave2_table(reference, replay, name, *, retail=False):
    """Compare labels/counts exactly and scored monetary/coverage columns in their units."""
    metadata = ["device", "seconds", "device_name"]
    a = reference.drop(columns=[col for col in metadata if col in reference])
    b = replay.drop(columns=[col for col in metadata if col in replay])
    pd.testing.assert_index_equal(a.columns, b.columns, obj=f"{name} columns")
    for column in a:
        left, right = a[column], b[column]
        label = f"{name}.{column}"
        if not pd.api.types.is_float_dtype(left) or (retail and column == 'rebated_months'):
            pd.testing.assert_series_equal(left, right, obj=label, check_exact=True)
            continue
        if not (np.isfinite(left).all() and np.isfinite(right).all()):
            raise AssertionError(f"Non-finite values in {label}")
        # All tolerances are absolute in the exported unit; whole ledger
        # balances can reach millions and must still agree within five cents.
        if retail:
            if 'usd_kwh' in column or 'share' in column or column.startswith('net_bill_change_pct'):
                atol = 1e-6
            elif 'usd' in column and '_per_home' not in column:
                atol = .05
            else:
                atol = 1e-5
        elif "coverage" in column:
            atol = 1e-4
        elif "per_mwh" in column or "usd_mwh" in column:
            atol = 0.001
        elif "usd" in column or "_ci" in column:
            atol = 0.01
        elif name.endswith("_purchases.parquet") and column.startswith("dfl_"):
            atol = 0.001
        else:
            atol = 1e-5
        pd.testing.assert_series_equal(left, right, obj=label, check_exact=False, rtol=0, atol=atol)


def frame(path):
    return pd.read_parquet(path) if path.suffix == '.parquet' else pd.read_csv(path)


def compare_retail_tables(reference_outputs, replay_outputs):
    """Independently compare the full citywide and group/equity CPU/GPU results."""
    retail_tables = [
        'citywide_bilevel/citywide_12854_bilevel_summary.csv', 'citywide_bilevel/validation.csv',
        'citywide_bilevel/citywide_bilevel_hourly.parquet',
        'tariff_economics/cluster_tariffs.csv', 'tariff_economics/protection_contracts.csv',
        'tariff_economics/borough_equity.csv', 'tariff_economics/household_months.parquet',
        'tariff_economics/posted_group_rates.parquet', 'tariff_economics/portfolio_hourly.parquet',
        'tariff_economics/daily.csv', 'tariff_economics/household_clusters.parquet',
        'tariff_economics/pretest_features.parquet',
    ]
    for path in retail_tables:
        a, b = (frame(folder / path) for folder in (reference_outputs, replay_outputs))
        compare_wave2_table(a, b, path, retail=True)
    return len(retail_tables)


def compare(root):
    deterministic = ['hedging/frontier.csv','hedging/hourly.parquet','hedging/daily.csv',
                     'transfer/hourly.parquet','transfer/summary.csv','transfer/household_monthly.parquet',
                     'transfer/daily.csv','transfer/paired_daily_ci.csv',
                     'stream/monthly.csv','stream/postings.csv','stream/fault_trace.csv',
                     'stream/lineage.csv','stream/graph_summary.csv']
    deterministic += [
        'multiyear/metrics.csv','multiyear/paired_daily_uncertainty.csv','multiyear/predictions.parquet',
        'citywide/summary.csv','citywide/components.csv','citywide/household_monthly.parquet',
        'zone_contest/metrics.csv','zone_contest/predictions.parquet','zone_contest/component_intervals.csv',
        'zone_neural/metrics.csv','zone_neural/predictions.parquet','zone_neural/operator_paired_intervals.csv',
        'zone_neural/operator_check.csv','zone_neural/operator_check_predictions.parquet',
        'residential_contest/weather_uncertainty_ablation.csv','residential_contest/metrics.csv','residential_contest/predictions.parquet','residential_contest/paired_intervals.csv',
        'purchase_contest/combined_comparisons.csv','purchase_contest/purchase_scores.csv','purchase_contest/predictions.parquet',
        'tariff_contest/summary.csv','tariff_contest/hourly.parquet','tariff_contest/bills.parquet',
        'citywide_tariff_contest/summary.csv','citywide_tariff_contest/contrasts.csv',
        'citywide_tariff_contest/hourly.parquet','citywide_tariff_contest/household_monthly.parquet',
        'registry/metrics.csv','registry/predictions.parquet','registry_contest/metrics.csv',
        'registry_contest/predictions.parquet','registry_contest/validation.csv','stations/point_scores.csv',
        'stations/quantile_scores.csv','thermal/exposure.csv','load_shape/summary.csv','load_shape/paired_intervals.csv',
    ]
    deterministic.extend([
        'partition_benchmark/primary_settlement.csv','partition_benchmark/citywide_settlement.csv',
        *['domain_sensitivities/'+file for file in (
            'hourly.parquet', 'bills.parquet', 'purchase_inputs.parquet', 'summary.csv',
            'contrasts.csv', 'daily.csv', 'monthly_finance.csv')],
        'evidence/calibration.csv', 'evidence/housing/smoke.csv', 'thermal_bilevel/winter_diagnostics.csv',
    ])
    deterministic += [
        "mfred/metrics.csv", "mfred/paired.csv", "mfred/coverage.csv", "mfred/validation.csv",
        "mfred/predictions.parquet", "mfred/daily.csv", "losalamos/metrics.csv",
        "losalamos/meter_scores.csv", "losalamos/daily_scores.parquet", "losalamos/example_forecasts.parquet",
        "registry_2026/metrics.csv", "registry_2026/monthly.csv", "registry_2026/by_zip.csv",
        "registry_2026/sensitivity.csv", "registry_2026/predictions.parquet", "registry_2026/forecasts.parquet",
        "housing_sampling/representative_100.csv", "housing_sampling/representative_hourly.parquet",
    ]
    for folder, tables in {
        "mfred_refits": ["origins.csv", "predictions.parquet", "metrics.csv", "paired.csv"],
        "losalamos_weather": ["metrics.csv", "fit_audit.parquet", "daily.parquet", "example.parquet"],
        "roster_settlement": ["summary.csv", "bills.csv", "daily.csv", "uncertainty.csv", "hourly.parquet", "bill_draws.csv"],
        "evidence/interactive": ["comparisons.csv"],
    }.items():
        deterministic.extend(f"{folder}/{table}" for table in tables)
    for path in deterministic:
        a,b=(frame(folder/'outputs'/path) for folder in (ROOT,root))
        pd.testing.assert_frame_equal(a,b,obj=path,check_exact=False,rtol=1e-7,atol=1e-7)
    device_tables = ["housing_sampling/draws.csv", "housing_sampling/summary.csv",
                     "household_neural/metrics.csv", "household_neural/predictions.parquet"]
    for path in device_tables:
        a, b = (frame(folder / "outputs" / path) for folder in (ROOT, root))
        pd.testing.assert_frame_equal(a, b, obj=path, check_exact=False, rtol=0, atol=0.001)
    cross_device = (
        "dfl/primary100_summary.csv", "dfl/mfred_summary.csv", "dfl/zonej_summary.csv",
        "dfl/primary100_validation.csv", "dfl/mfred_validation.csv", "dfl/zonej_validation.csv",
        "dfl/primary100_purchases.parquet", "dfl/mfred_purchases.parquet", "dfl/zonej_purchases.parquet",
        "multizone_nyiso/multizone_stgat_settlement.csv", "multizone_nyiso/validation.csv",
        "multizone_nyiso/ablation.csv", "multizone_nyiso/quanto_decomposition.csv",
        "multizone_nyiso/johnsons_su_distributional_nll.csv",
        "multizone_nyiso/multizone_stgat_predictions.parquet", "multizone_nyiso/mfred_strict_predictions.parquet",
        "physical_thermal/physical_2r2c_summary.csv", "physical_thermal/trajectories.parquet",
        "physical_thermal/dwelling_parameters.parquet",
        "multizone_nyiso/distribution_parameters.parquet",
    )
    for path in cross_device:
        a, b = (frame(folder / "outputs" / path) for folder in (ROOT, root))
        compare_wave2_table(a, b, path)
    path = "electrification/summary.csv"
    a, b = (frame(folder / "outputs" / path).drop(columns=["stackelberg_gpu_seconds"]) for folder in (ROOT, root))
    pd.testing.assert_frame_equal(a, b, obj=path, check_exact=False, rtol=1e-4, atol=.05)
    retail_count = compare_retail_tables(ROOT/'outputs', root/'outputs')
    selection_files = ["mfred/selection.json", "losalamos/selection.json", "registry_2026/coverage.json"]
    for path in selection_files:
        assert json.loads((ROOT/"outputs"/path).read_text()) == json.loads((root/"outputs"/path).read_text()), path
    p='outputs/temporal/predictions.parquet'
    ref,pred=(pd.read_parquet(folder/p) for folder in (ROOT,root))
    assert len(pred)==4417 and pred.fit_history_end_utc.nunique()==27
    pd.testing.assert_series_equal(pred.timestamp_utc,ref.timestamp_utc)
    neural=max((abs(ref[c]-pred[c]).max() for c in ['temporal_weather_cpu','temporal_no_weather_cpu']))
    np.testing.assert_allclose(neural,0.,rtol=0,atol=1e-3)
    qa_tables = {
        'questions_lexical.csv': ['seconds'],
        'retrieval_predictions.csv': ['seconds'],
        'retrieval_summary.csv': ['median_ms', 'p95_ms'],
    }
    for name, timings in qa_tables.items():
        original, fresh = (
            pd.read_csv(folder/'outputs/evidence'/name).drop(columns=timings)
            for folder in (ROOT, root)
        )
        pd.testing.assert_frame_equal(original, fresh, obj=name)
    new = pd.read_csv(root/'outputs/evidence/questions_lexical.csv')
    qa_settings = 'outputs/evidence/retrieval_settings.json'
    if json.loads((ROOT/qa_settings).read_text()) != json.loads((root/qa_settings).read_text()):
        raise ValueError('Unequal retrieval development or selection settings')
    predictions = pd.read_csv(root/'outputs/evidence/retrieval_predictions.csv')
    selected_mode = json.loads((root/qa_settings).read_text())['selected']['mode']
    selected = predictions.loc[predictions['mode'] == selected_mode]
    fixtures = {
        'original': 'evidence_questions.csv',
        'extension': 'evidence_extension_test.csv',
        'followup': 'evidence_followup_audit.csv',
        'problem_studies': 'evidence_problem_studies.csv',
    }
    assert set(selected.suite) == set(fixtures)
    for suite, fixture in fixtures.items():
        questions = pd.read_csv(root/'data/evaluation'/fixture)
        checked = selected.loc[selected.suite.eq(suite)]
        pd.testing.assert_frame_equal(
            questions[['question','expected']].reset_index(drop=True),
            checked[['question','expected']].reset_index(drop=True),
        )
    if selected.question.duplicated().any():
        raise ValueError('Evaluation questions must be distinct across the held-out fixtures')
    by_suite = selected.groupby('suite').correct.agg(['count', 'sum'])
    qa_suites = {k: dict(questions=int(v['count']), correct=int(v['sum'])) for k,v in by_suite.iterrows()}
    cpu=json.loads((root/'outputs/temporal/run.json').read_text())
    assert cpu['device']==['cpu'] and cpu['gpu_name'] is None
    return dict(additional_tables_checked=len(deterministic), cross_device_tables_checked=len(cross_device) + 1,
                retail_tables_checked=retail_count,max_cpu_forecast_error_vs_reference_kwh=float(neural),
                cpu_gpu_housing_tables_checked=len(device_tables), housing_selection_files_checked=len(selection_files),
                neural_test_hours=len(pred),device=cpu['device'],evidence_questions=len(selected), lexical_evaluation_questions=len(new),
                correct_retrieval_answers=int(selected.correct.sum()), evidence_by_suite=qa_suites,
                additional_retrieval_tables_checked=len(qa_tables), retrieval_settings_matched=True)


def check_service(root,env):
    # A temporary loopback server exercises the same free-text entry point as the viewer.
    command=[sys.executable, '-m','src.evidence', 'serve', '--port', '0']
    process=subprocess.Popen(command,cwd=root,env=env,stdout=subprocess.PIPE,text=True)
    try:
        line=process.stdout.readline().strip()
        if not line.startswith('Open http://127.0.0.1:'):
            raise RuntimeError(f'Local evidence service did not start: {line}')
        link=line.removeprefix('Open ')
        with urlopen(link,timeout=10) as resp:
            assert resp.status==200 and b'freeForm' in resp.read()
        base='http://'+urlsplit(link).netloc
        message=json.dumps({'question':"How much did weather improve the ridge model's prediction error?"}).encode()
        request=Request(base+'/api/ask',data=message,headers={'Content-Type':'application/json'})
        with urlopen(request,timeout=10) as resp:
            answer=json.load(resp)
        assert answer['scope'] == 'all'
        assert answer['evidence']['id']=='accuracy'
        extended=json.dumps({'question': 'How many quarter-hour source observations supported the full NYC housing replay?'}).encode()
        probe=Request(base+'/api/ask',data=extended,headers={'Content-Type':'application/json'})
        with urlopen(probe,timeout=10) as response:
            assert json.load(response)['evidence']['id']=='fullcohort'
        housing = json.dumps({"question": "What was the measured Manhattan apartment forecast error in 2022?"}).encode()
        probe = Request(base+"/api/ask", data=housing, headers={"Content-Type": "application/json"})
        with urlopen(probe, timeout=10) as response:
            assert json.load(response)["evidence"]["id"] == "mfred_forecast"
        unsupported = json.dumps({"question": "What did each Manhattan tenant pay under the experimental tariff?"}).encode()
        request = Request(base+"/api/ask", data=unsupported, headers={"Content-Type": "application/json"})
        with urlopen(request, timeout=10) as response:
            assert json.load(response)["evidence"] is None
    finally:
        process.terminate()
        process.wait(timeout=10)


def portable_receipt(root, timings, primary_tables, link_counts):
    """Record evidence from a successful scratch run without machine-specific paths."""
    portable = {}
    for command, seconds in timings.items():
        if command.startswith('scripts/compare_replays.py '):
            command = 'scripts/compare_replays.py <release> <scratch>'
        if ' --browser ' in command:
            command = command.split(' --browser ', 1)[0] + ' --browser <chromium>'
        portable[command] = seconds
    browser_tests = [
        page for script, page in [('check_site.py', 'dashboard/index.html'),
                                  ('check_market_history.py', 'dashboard/demo.html#marketExplorer'),
                                  ('check_dashboard.py', 'dashboard/demo.html#householdSection'),
                                  ('check_lab.py', 'dashboard/demo.html#experiments'),
                                  ('check_pricing.py', 'dashboard/demo.html#pricing')]
        if any(name.startswith('scripts/' + script) for name in portable)
    ]
    packages = {name: version(name) for name in (
        'numpy', 'scipy', 'scikit-learn', 'pandas', 'pyarrow', 'torch', 'pyspark', 'onnxruntime'
    )}
    from threadpoolctl import threadpool_info
    backends = sorted({(lib['internal_api'], lib['version']) for lib in threadpool_info()
                       if lib['user_api'] == 'blas'})
    return dict(**compare(root), primary_tables_checked=primary_tables, seeded_outputs=INPUTS,
                package_versions=packages, parent_blas=backends,
                commands_seconds=portable, total_command_seconds=round(sum(portable.values()), 3),
                local_evidence_service='passed', cpu_environment=json.loads((root/'outputs/temporal/run.json').read_text()),
                browser_tests=browser_tests, release_links=link_counts,
                scope='Fresh replay on bundled inputs with CUDA hidden. Raw archives and GGUF weights were absent. The bundled ONNX encoder ran locally. The published machine measurements listed under seeded_outputs were carried forward.')


def stage_publication(root, verifier):
    """Stage the published question sets, GPU measurements and offline presentation together."""
    for folder in ('docs', 'data/evaluation', 'dashboard/vendor', 'dashboard/assets'):
        shutil.copytree(ROOT / folder, root / folder, dirs_exist_ok=True)
    for pattern in ('src/evidence*.py', 'scripts/build_*.py', 'scripts/check_*.py',
                    'scripts/publish_housing.py', 'scripts/report_comparisons.py', 'dashboard/*.html', 'dashboard/*.js',
                    'dashboard/*.css'):
        for path in ROOT.glob(pattern):
            copy_item(root, path.relative_to(ROOT))
    copy_item(root, verifier)
    copy_item(root, 'outputs/validation')


def prepare(root):
    for rel in ['README.md','src','scripts','requirements','requirements.txt','docs','data/README.md','data/gcp_review','data/processed',
                'data/weather','data/multiyear','data/citywide','data/forecast_upgrade','data/residential_replication','data/thermal','data/registry','data/mfred','data/losalamos','data/losalamos_weather','data/registry_2026','data/household_neural','data/electrification','data/multizone_nyiso','data/evaluation','data/scaling/cohort.csv','dashboard/vendor','dashboard/assets','deliverables/report.pdf']:
        copy_item(root,rel)
    for path in (ROOT/'dashboard').iterdir():
        if path.is_file(): copy_item(root,path.relative_to(ROOT))
    # Scientific checks consume only portable meters, model predictions and timing trials.
    # The independent evidence evaluation has its own publication inputs.
    gpu_verifier = 'outputs/evidence/gpu_verifier'
    for rel in INPUTS:
        if rel not in (gpu_verifier, 'outputs/thermal_bilevel', 'outputs/validation'):
            copy_item(root, rel)
    (root/'dashboard/data').mkdir(exist_ok=True)
    assert not (root/'data/raw').exists()

def run(parent, browser_check, browser, checkpoints=False, resume=None):
    root=Path(tempfile.mkdtemp(prefix='nyc-electricity-cpu-',dir=parent)).resolve()
    print(f'Fresh replay directory: {root}',flush=True)
    gpu_verifier = 'outputs/evidence/gpu_verifier'
    env={**os.environ,'CUDA_VISIBLE_DEVICES':'','OPENBLAS_NUM_THREADS':'1','OMP_NUM_THREADS':'1',
         'MKL_NUM_THREADS':'1','PYTHONDONTWRITEBYTECODE':'1'}
    manifest={}
    commands=STEPS.copy()
    if (ROOT / "outputs/gpu_benchmark/gcp_cloud/run_receipt.json").is_file():
        index = commands.index(['-m', 'src.gpu_system_benchmark', '--check']) + 1
        commands.insert(index, ['-m', 'src.gcp_cloud_benchmark', '--check'])
    if browser_check or browser:
        flags=['--browser',str(Path(browser).resolve())] if browser else []
        commands += [[f'scripts/{script}.py', *flags] for script in (
            'check_site', 'check_market_history', 'check_dashboard', 'check_lab', 'check_pricing')]
    commands += [['scripts/compare_replays.py',str(ROOT),str(root)]]
    primary_tables = None
    link_counts = None
    start = 0
    if resume is None:
        prepare(root)
    else:
        start, manifest = cpu_checkpoint.restore(resume, root, ROOT, commands)
        print("Resuming verified scratch run after", start, "steps.", flush=True)
    boundaries = {cmd: name for name, cmd in cpu_checkpoint.BOUNDARIES.items()}
    for i, command in enumerate(commands[start:], start=start):
        stage = boundaries.get(" ".join(command))
        if checkpoints and stage and i > start:
            cpu_checkpoint.checkpoint(parent, root, stage, manifest)
        if command == ['-m', 'src.thermal_bilevel', '--scenario', 'cooling', '--check']:
            copy_item(root, 'outputs/thermal_bilevel')
        if command == ['-m', 'src.evidence', 'build']:
            stage_publication(root, gpu_verifier)
            # The archived inference used the published GPU ledger. Check its
            # exact source pins there, then independently check the frozen GPU
            # decisions and freshly built CPU catalog within the scratch run.
            started = time.perf_counter()
            subprocess.run([sys.executable, '-m', 'src.evidence_verifier_benchmark', '--check'],
                           cwd=ROOT, env=env, check=True)
            manifest['published GPU verifier --check'] = round(time.perf_counter()-started, 3)
        started=time.perf_counter()
        print('Running', *command, flush=True)
        if command[0] in ('scripts/compare_replays.py', 'scripts/check_local_links.py'):
            output=subprocess.check_output([sys.executable,*command],cwd=root,env=env,text=True)
            print(output, end='', flush=True)
            if command[0]=='scripts/compare_replays.py':
                primary_tables=int(re.search(r'Matched all columns in (\d+) ',output).group(1))
            else:
                links, sources=re.search(r'Verified (\d+) local dashboard links and (\d+) evidence source references',output).groups()
                link_counts=dict(dashboard=int(links), evidence_sources=int(sources))
        else:
            subprocess.run([sys.executable,*command],cwd=root,env=env,check=True)
        manifest[' '.join(command)] = round(time.perf_counter()-started,3)
    check_service(root,env)
    receipt=portable_receipt(root, manifest, primary_tables, link_counts)
    (root/'replay-receipt.json').write_text(json.dumps(receipt,indent=2)+'\n')
    print(f'Passed all CPU replay checks. Results, dashboards and replay-receipt.json: {root}')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--parent',type=Path,help='Existing directory to contain a new scratch checkout')
    p.add_argument('--check-browser',action='store_true',help='Also run the Playwright browser checks')
    p.add_argument('--browser', default=os.environ.get('REPLAY_CHROMIUM'),
                   help='Existing Chromium executable; defaults to REPLAY_CHROMIUM and enables the browser tests')
    p.add_argument('--checkpoints', action='store_true',
                   help='Keep a separate verified copy at each stage boundary')
    p.add_argument('--resume', type=Path,
                   help='Resume a trusted local checkpoint in a new scratch directory')
    args=p.parse_args()
    run(args.parent,args.check_browser,args.browser,args.checkpoints,args.resume)
