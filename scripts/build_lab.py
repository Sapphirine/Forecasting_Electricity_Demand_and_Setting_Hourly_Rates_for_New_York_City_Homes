"""Write the offline experiment viewer from model, risk and replay tables."""
import json
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs"
if __package__:
    from .release_manifest import inventory, local_file
else:
    from release_manifest import inventory, local_file


def study_table_paths():
    """Only reviewed CSVs are embedded in the offline browser bundle."""
    names = inventory("lab-tables")
    if any(path.parts[0] != "outputs" or path.suffix != ".csv" for path in names):
        raise ValueError("The lab inventory only accepts CSVs in outputs/")
    return [local_file(path) for path in names]


def study_tables():
    tables = {}
    for path in study_table_paths():
        data = pd.read_csv(path, float_precision="round_trip")
        if path.name in {"caps.csv", "incentives.csv", "recovery_prices.csv", "recovery_months.csv"}:
            data["allowance"] = data["allowance"].replace(float("inf"), "Uncapped")
        # Preserve absent measurements as JSON null. Compact rows share one header per table.
        values = data.astype(object).where(data.notna(), None)
        tables[path.relative_to(OUT).as_posix()] = dict(columns=data.columns.tolist(), rows=values.values.tolist())
    return tables


def load_json(path):
    return json.loads((OUT / path).read_text())


def records(path):
    d = pd.read_csv(OUT / path, keep_default_na=False)
    return d.round(7).to_dict(orient="records")


def main():
    d = pd.read_parquet(OUT / "temporal/intervals.parquet").sort_values("timestamp_utc")
    allowed = ["ridge_weather", "temporal_weather_cpu", "weekly_naive", "ridge_no_weather", "temporal_no_weather_cpu"]
    d = d.loc[d.model.isin(allowed)].copy()
    local = d.timestamp_utc.dt.tz_convert("America/New_York")
    d["day"], d["hour"] = local.dt.strftime("%Y-%m-%d"), local.dt.strftime("%H:%M %Z")
    days = {}
    for (day, model), part in d.groupby(["day","model"]):
        cut = days.setdefault(day, {"hours": part.hour.tolist(),"actual":part.actual_kwh.round(3).tolist(),"models":{}})
        if part.hour.tolist() != cut["hours"]:
            raise ValueError("Mismatched delivery hours across models")
        points = part[["point_kwh", "lower_kwh", "upper_kwh"]].round(3).values.tolist()
        cut["models"][model] = [r + [bool(hit)] for r, hit in zip(points, part.covered)]
    content = {
        "study_tables": study_tables(),
        "operator_neural": [r for r in records("zone_neural/operator_check.csv") if r["model"] == "neural_combined" and r["stage"] == "test"],
        "neural_challenge": [r for r in records("zone_neural/metrics.csv") if r["stage"] == "test"],
        "monthly_challenge": records("registry_contest/metrics.csv"),
        "city_tariffs": records("citywide_tariff_contest/summary.csv"),
        "grid_challenge": records("purchase_contest/forecast_scores.csv"),
        "grid_comparisons": records("purchase_contest/combined_comparisons.csv"),
        "grid_rules": [r for r in records("purchase_contest/purchase_scores.csv") if r["selected"]],
        "home_models": [r for r in records("residential_contest/metrics.csv") if r["stage"] == "test"],
        "home_choices": load_json("residential_contest/selection.json"),
        "home_ci": records("residential_contest/paired_intervals.csv"),
        "retail": [r for r in records("tariff_contest/summary.csv") if r["period"] == "test"],
        "partition_times": records("partition_benchmark/summary.csv") if (OUT / "partition_benchmark/summary.csv").is_file() else [],
        "domain_scenarios": records("domain_sensitivities/summary.csv") if (OUT / "domain_sensitivities/summary.csv").is_file() else [],
        "dfl_zone": records("dfl/zonej_summary.csv") if (OUT / "dfl/zonej_summary.csv").is_file() else [],
        "multizone_stgat": records("multizone_nyiso/multizone_stgat_settlement.csv") if (OUT / "multizone_nyiso/multizone_stgat_settlement.csv").is_file() else [],
        "electrification": records("electrification/summary.csv") if (OUT / "electrification/summary.csv").is_file() else [],
        "electrification_overview": load_json("electrification/electrification_overview.json") if (OUT / "electrification/electrification_overview.json").is_file() else {},
        "tariff_choice": load_json("tariff_contest/choice.json")["selected"],
        "bill_comparison": load_json("tariff_contest/bill_comparison.json"),
        "year_scores":records("multiyear/metrics.csv"), "year_ci":records("multiyear/paired_daily_uncertainty.csv"),
        "registry":records("registry/metrics.csv"), "registry_design":load_json("registry/design.json"),
        "population":records("citywide/summary.csv"), "population_design":load_json("citywide/run.json"),
        "days":days,"models":allowed,"metrics":records("temporal/metrics.csv"),
        "hedges":records("hedging/frontier.csv"),"lineage":records("stream/lineage.csv"),
        "postings":records("stream/postings.csv"),"stream":load_json("stream/evidence.json"),
        "release_cards": load_json("evidence/systems_cards.json") + load_json("evidence/thermal_cards.json"),
        "transfer":load_json("transfer/evidence.json"),"cards":load_json("evidence/cards.json"),
    }
    p=ROOT/"dashboard/data/lab.js"
    p.write_text("window.EXPERIMENTS="+json.dumps(content,separators=(",",":"),allow_nan=False,ensure_ascii=True)+";\n")
    print(f"Packaged {len(days)} interval days, {len(content['lineage'])} decision paths, "
          f"{len(content['cards'])} evidence cards and {len(content['study_tables'])} comparison tables.")


if __name__=="__main__":
    main()
