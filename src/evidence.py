"""Retrieve audited result cards; an optional on-device LLM selects evidence from the shortlist."""
import argparse
import hashlib
import json
import os
from pathlib import Path

import pandas as pd
if not __package__:
    from _entrypoint import direct_script_package
    __package__ = direct_script_package()

from .evidence_catalog import add_extensions, add_problem_studies
from .evidence_retrieval import MODES

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs/evidence"
MODEL_NAME = "qwen2.5-1.5b-instruct-q4_k_m.gguf"
MODEL = ROOT / "data/raw/models" / MODEL_NAME
MODEL_SHA = "6a1a2eb6d15622bf3c96857206351ba97e1af16c30d7a74ee38970e434e9407e"
MODEL_REV = "91cad51170dc346986eccefdc2dd33a9da36ead9"
MODEL_URL = f"https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct-GGUF/resolve/{MODEL_REV}/{MODEL_NAME}"


def pin_sources(paths):
    sources = []
    for path in paths:
        with (ROOT / path).open("rb") as stream:
            digest = hashlib.file_digest(stream, "sha256").hexdigest()
        sources.append(dict(path=path, sha256=digest))
    return sources


def build_system_cards():
    """Publish verified systems sources alongside the frozen retrieval benchmark."""
    base = "outputs/gpu_benchmark"
    prefix = f"{base}/gcp_cloud"
    path = f"{prefix}/cloud_engine_summary.csv"
    if not (ROOT / path).is_file():
        return
    annual = pd.read_csv(ROOT / path).query("homes == 250000 and query == 'all_months'").set_index("phase")
    bq, spark = annual.loc["uncached"], annual.loc["gcs"]
    cards = [dict(
        id="cloud_integer_aggregation",
        title="Did BigQuery and distributed Spark match the 250,000-home annual ledger?",
        answer=f"Both engines matched the integer watt-hours and row counts for all 8,760 hours of the 2,190,000,000-row panel. "
               f"BigQuery took {bq.seconds:.3f} seconds uncached at ${bq.cost_usd:.3f} list cost. "
               f"Dataproc Spark took {spark.seconds:.2f} seconds from GCS at ${spark.cost_usd:.3f} list cost.",
        selector="250000 / all_months / uncached and gcs",
        sources=pin_sources((path, f"{prefix}/run_receipt.json")),
    )]
    a100 = f"{base}/a100/summary.csv"
    if (ROOT / a100).is_file():
        cuda = pd.read_csv(ROOT / a100).query("engine == 'cuda_tensor_engine'")
        scan = cuda.query("homes == 250000 and query == 'all_months'").iloc[0]
        tariff = cuda.query("homes == 12854 and query == 'daily_tariff_grid'").iloc[0]
        cards.append(dict(
            id="spot_a100_scaling",
            title="How did the Spot A100 handle the annual scan and single-batch tariff grid?",
            answer=f"The warm 2.19-billion-row scan took {scan.warm_seconds:.2f} seconds. The 12,854-home tariff "
                   f"sweep used one {int(tariff.household_batch):,}-home batch and reached "
                   f"{tariff.schedules_per_second/1e6:.1f} million schedules per second.",
            selector="cuda_tensor_engine / 250000 all_months and 12854 daily_tariff_grid",
            sources=pin_sources((a100, f"{base}/a100/engine_metadata.json",
                                 f"{base}/a100/matched100k/summary.csv", f"{base}/a100/vertex_job.json")),
        ))
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "systems_cards.json").write_text(json.dumps(cards, indent=2, ensure_ascii=False) + "\n")


def build_thermal_cards():
    """Pin the full posted-rate experiment separately from the frozen verifier passages."""
    cards = []
    for scenario, cohort in (("cooling", "original cooling systems"), ("upgrade12", "Upgrade 12 heat pumps")):
        prefix = f"outputs/thermal_bilevel/{scenario}"
        scores = pd.read_csv(ROOT / prefix / "summary.csv").set_index("policy")
        flat, joint, ramp = (scores.loc[policy] for policy in ("flat_deadband", "joint", "joint_ramp"))
        run = json.loads((ROOT / prefix / "run.json").read_text())
        job = json.loads((ROOT / prefix / "vertex_job.json").read_text())
        machine = job["jobSpec"]["workerPoolSpecs"][0]["machineSpec"]
        expected = {"machineType": "a2-highgpu-1g", "acceleratorType": "NVIDIA_TESLA_A100", "acceleratorCount": 1}
        if (run["smoke"] or run["device"] != "cuda" or run["dtype"] != "float64" or
                run["gradient_homes"] != 12854 or scores.homes.ne(12854).any() or scores.hours.ne(4417).any()):
            raise ValueError(f"The {scenario} evidence card requires a full 12,854-home GPU run.")
        if (not job["name"].startswith("projects/REPLACE_GCP_PROJECT_NUMBER/locations/us-central1/customJobs/") or
                job["state"] != "JOB_STATE_SUCCEEDED" or job["jobSpec"]["scheduling"]["strategy"] != "SPOT" or
                any(machine.get(key) != value for key, value in expected.items())):
            raise ValueError(f"The {scenario} cloud receipt does not identify a completed Columbia Spot A100 job.")
        text = (
            f"For 12,854 simulated homes with {cohort}, the joint tariff reduced the mean daily peak by "
            f"{joint.daily_peak_cut_kw:,.2f} kW against a flat deadband "
            f"(seven-day block-bootstrap 95% interval {joint.ci_low_kw:,.2f} to {joint.ci_high_kw:,.2f} kW). "
            f"With a ramp penalty the mean secondary rebound was {ramp.secondary_rebound_kw_per_hour:,.2f} kW/h. "
            f"The joint tariff incurred ${joint.wholesale_usd:,.2f} in procurement and "
            f"${joint.seasonal_rebate_usd:,.2f} in seasonal rebates. Its maximum interior excursion "
            f"was {joint.max_interior_c:.3f} °C."
        )
        paths = [f"{prefix}/{name}" for name in
                 ("summary.csv", "posts.parquet", "hourly.parquet", "bills.parquet", "run.json", "vertex_job.json")]
        if scenario == "upgrade12":
            audit_path = "data/thermal/bilevel/source_audit.json"
            audit = json.loads((ROOT / audit_path).read_text())
            paths.append(audit_path)
            text += (f" The November–December 06:00–10:00 peak was {flat.winter_morning_peak_kw:,.2f} kW "
                     f"under flat control and {joint.winter_morning_peak_kw:,.2f} kW under the joint tariff. "
                     f"In the yearlong source profiles, the citywide winter-to-summer maximum demand ratio "
                     f"was {audit['citywide_upgrade12']['winter_to_summer']:.3f}. The ratio was "
                     f"{audit['original_100_upgrade12']['winter_to_summer']:.3f} among the original 100 homes.")
        cards.append(dict(
            id=f"joint_tariff_{scenario}", title=f"How did the joint tariff perform for homes with {cohort}?",
            answer=text, selector=f"{scenario} / July–December 2018 / four retail policies",
            sources=pin_sources(paths),
        ))
    (OUT / "thermal_cards.json").write_text(json.dumps(cards, indent=2, ensure_ascii=False) + "\n")


def build_cards():
    metric_file = "outputs/forecast/metrics.csv"
    policy_file = "outputs/policy/summary.csv"
    m = pd.read_csv(ROOT / metric_file).set_index(["target", "family", "inputs"])
    s = pd.read_csv(ROOT / policy_file).set_index(["forecast", "policy", "response", "allowance"])
    q = json.loads((ROOT / "data/processed/quality.json").read_text())
    param = json.loads((ROOT / "outputs/policy/parameters.json").read_text())
    def policy(arm="weather", schedule="optimized", cap=0.02):
        return s.loc[arm, schedule, "standard", cap]
    def metric(arm):
        return m.loc["portfolio_kwh", "ridge", arm].mae
    w, n = policy(), policy("no_weather")
    gap = policy("no_weather", "flat").cost_usd - policy("weather", "flat").cost_usd
    cards = []
    def add(key, title, answer, selector, *paths):
        cards.append(dict(id=key, title=title, answer=answer, selector=selector, sources=pin_sources(paths)))
    add("accuracy", "How accurate was the primary demand forecast?",
        f"Weather reduced the selected ridge model's mean absolute error from {metric('no_weather'):.2f} to {metric('weather'):.2f} kWh per portfolio hour, a {100*(1-metric('weather')/metric('no_weather')):.1f}% reduction over 4,417 test hours.",
        "portfolio_kwh / ridge / no_weather and weather", metric_file)
    add("procurement", "How much wholesale purchasing cost did weather save?",
        f"The 100-home supplier spent ${w.cost_usd:,.2f} with weather and ${n.cost_usd:,.2f} with history only under peak-aware pricing. The six-month difference was ${n.cost_usd-w.cost_usd:,.2f}. With flat pricing alone, weather saved ${gap:,.2f}.",
        "optimized and flat / standard / 2% / same forecast pair", policy_file)
    add("peak", "Did adding weather reduce maximum portfolio demand?",
        f"The largest hourly peak was {w.peak_kw:.3f} kW in each optimized forecast arm. The mean daily maximum was {w.average_daily_peak_kw:.3f} kW with weather and {n.average_daily_peak_kw:.3f} kW with history alone.",
        "optimized / standard / 2% / both forecast arms", policy_file)
    add("margin", "Did the supplier recover its costs after rebates?",
        f"At the 2% allowance the weather-informed optimized supplier's energy margin was −${abs(w.margin_usd):,.2f}. Procurement exceeded net revenue in {int(w.shortfall_months)} test months. This ledger covers wholesale energy and the retail energy charge.",
        "weather / optimized / standard / 2%", policy_file)
    add("rebates", "How much did monthly customer protection cost?",
        f"With the weather-informed optimized schedule, rebates were ${policy(cap=0).rebate_usd:.2f} at a 0% allowance, ${w.rebate_usd:.2f} at 2% and ${policy(cap=.05).rebate_usd:.2f} at 5%. At 2%, {int(w.unique_recipients)} distinct households received a rebate.",
        "weather / optimized / standard / three allowance rows", policy_file)
    add("flex", "Which appliances and how much energy could households shift?",
        f"Participants could shift clothes-washer, dryer and dishwasher electricity. Heating and cooling were fixed. Under the standard assumptions {param['participants']['standard']} of 100 households participated and moved {w.shifted_kwh:.2f} kWh in six months.",
        "standard participants and optimized weather scenario", policy_file, "outputs/policy/parameters.json","docs/pricing.md")
    add("cohort", "Which homes and how much data were in the primary study?",
        f"The primary cohort has {q['profiles']} occupied modeled homes across the five NYC counties. They contribute {q['source_quarter_hours']:,} real ResStock quarter-hour records, or {q['household_hours']:,} household-hours during 2018.",
        "profiles, source_quarter_hours, household_hours, cohort_counties", "data/processed/quality.json")
    add("timeline", "When did purchase and retail price decisions occur?",
        "The supplier bought at 04:00 New York time on the previous day. It posted its tariff at 16:00 after day-ahead clearing. Weather cycles were eligible only after an assumed six-hour dissemination delay.",
        "purchase cutoff, tariff posting and weather availability", "docs/pricing.md", "data/weather/README.md")
    scale = pd.read_csv(ROOT / "outputs/forecast/scaling.csv").query("households==1000")
    secs = scale.groupby("engine").transform_seconds.median()
    add("scale", "How did Spark compare with pandas at 1,000 homes?",
        f"At {int(scale.raw_intervals.iloc[0]):,} quarter-hour rows the median transform took {secs.pandas:.2f} s in pandas and {secs.spark:.2f} s with local Spark. Spark startup was measured separately.",
        "households=1000 / median transform_seconds by engine", "outputs/forecast/scaling.csv")
    cluster = pd.read_csv(ROOT / "outputs/forecast/cluster_summary.csv").set_index("group")
    low, high = cluster.loc["Lower flex"], cluster.loc["Higher flex"]
    add("groups", "What household groups were found by clustering?",
        f"Pre-test K-means placed {int(low.households)} homes in the lower-flex group and {int(high.households)} in higher flex. Their mean eligible shares were {100*low.mean_flex_share:.2f}% and {100*high.mean_flex_share:.2f}%. Groups received a common tariff.",
        "Lower flex and Higher flex rows", "outputs/forecast/cluster_summary.csv")
    add("clock", "How were daylight-saving transitions and negative prices treated?",
        f"The annual panel retains one 23-hour spring day and one 25-hour fall day. Interval starts are in UTC. It includes {q['negative_rt_hours']} negative hourly real-time prices.",
        "local_day_lengths and negative_rt_hours", "data/processed/quality.json", "data/README.md")
    add("fallback", "What happened when the rate search found no feasible tariff?",
        f"The weather-informed optimized arm posted the flat fallback on {int(w.fallback_days)} of 184 test days when its projected margin screen rejected all candidate schedules.",
        "weather / optimized / standard / fallback_days", policy_file, "docs/pricing.md")
    add_extensions(ROOT, add)
    add_problem_studies(ROOT, add)
    if len({c["id"] for c in cards}) != len(cards):
        raise ValueError("Evidence card IDs must be unique")
    return cards


class LocalSelector:
    def __init__(self, path, device='auto', gate_only=False):
        from llama_cpp import Llama, LlamaGrammar, llama_supports_gpu_offload
        capable = llama_supports_gpu_offload()
        if device == 'cuda' and not capable:
            raise ValueError('Explicit GPU selection requires a GPU-offload-enabled llama.cpp build.')
        gpu = capable and device != 'cpu'
        self.device = 'gpu_offload' if gpu else 'cpu'
        self.gate_only = gate_only
        with path.open("rb") as f:
            if hashlib.file_digest(f, "sha256").hexdigest() != MODEL_SHA:
                raise ValueError("Unexpected model SHA-256. Use the pinned study weights.")
        self.llm = Llama(model_path=str(path), n_gpu_layers=-1 if gpu else 0, n_ctx=1536, n_threads=4,
                         n_threads_batch=4, seed=6893, verbose=False)
        from threading import Lock
        self.lock = Lock()
        self.grammar = LlamaGrammar.from_string('root ::= [0-4]', verbose=False)

    def select(self, question, cards):
        # Only the optional llama.cpp context needs exclusive access.
        if not self.lock.acquire(blocking=False):
            raise BlockingIOError("Selector in use")
        try:
            return self._select(question, cards)
        finally:
            self.lock.release()

    def _select(self, question, cards):
        choices = "\n".join(f"{i}. {c['title']} {c['answer']}" for i,(c,_) in enumerate(cards,1))
        prompt = ("Select the one passage which answers the specific question in full. "
                  "For missing evidence, a different time period, or a different outcome, choose 0. "
                  "Respond with one digit: 0, 1, 2, 3 or 4.")
        reply = self.llm.create_chat_completion(messages=[{"role":"system","content":prompt},
            {"role":"user","content":f"Passages:\n{choices}\n\nQuestion: {question}\nChoice:"}],
            temperature=0, max_tokens=2, grammar=self.grammar)
        choice = int(reply["choices"][0]["message"]["content"].strip())
        return (int(choice > 0) if self.gate_only else choice) if 0 <= choice <= len(cards) else 0


def answer(question, retriever, selector=None):
    question = question.strip()
    if not 1 <= len(question) <= 500:
        raise ValueError("Enter a question of 1–500 characters.")
    ranked = retriever.rank(question)
    choice = 0
    if selector:
        choice = selector.select(question, ranked)
    elif ranked[0][1] >= retriever.floor:
        choice = 1
    return {"evidence": ranked[choice-1][0] if choice else None,
            "candidates": [{"id": c["id"], "score": round(v,5)} for c,v in ranked]}


def fetch_model(path):
    import requests
    import tempfile
    path.parent.mkdir(exist_ok=True, parents=True)
    if path.exists():
        with path.open("rb") as f:
            if hashlib.file_digest(f, "sha256").hexdigest() == MODEL_SHA:
                return
    with tempfile.TemporaryDirectory(dir=path.parent) as tmp:
        target = Path(tmp)/MODEL_NAME
        with requests.get(MODEL_URL,stream=True,timeout=(15,90)) as r, target.open("wb") as out:
            r.raise_for_status()
            for block in r.iter_content(2**20): out.write(block)
        with target.open("rb") as f:
            if hashlib.file_digest(f,"sha256").hexdigest()!=MODEL_SHA: raise ValueError("Model digest mismatch.")
        os.replace(target,path)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("operation", choices=["build","fetch","evaluate","ask","serve"])
    p.add_argument("question",nargs="?")
    llm = p.add_mutually_exclusive_group()
    llm.add_argument("--llm",action="store_true", help="Use Qwen to select or decline one of four cards")
    llm.add_argument("--llm-gate",action="store_true",help="Let Qwen decline; keep the leading hybrid card when accepted")
    p.add_argument("--model",type=Path,default=MODEL)
    p.add_argument("--port",type=int,default=8765)
    p.add_argument("--retrieval", choices=MODES, help="Override the development-selected retriever for ask or serve")
    p.add_argument("--scope", choices=["all", "benchmark", "housing"],
                   help="Choose the question collection for ask; the live service accepts a scope per request")
    p.add_argument("--device", choices=["auto","cpu","cuda"], default="auto",
                   help="Qwen device; auto uses GPU offload when supported by the installed llama.cpp")
    args=p.parse_args()
    if args.operation=="fetch":
        fetch_model(args.model);print(args.model);return
    if args.scope is not None and args.operation != "ask":
        p.error("--scope applies to ask. The service accepts a scope with each question.")
    cards = build_cards()
    if args.operation=="build":
        OUT.mkdir(parents=True,exist_ok=True)
        from .evidence_evaluation import calibrate
        calibrate(cards)
        build_system_cards()
        build_thermal_cards()
        (OUT/"cards.json").write_text(json.dumps(cards,indent=2,ensure_ascii=False)+"\n")
    elif args.operation=="evaluate":
        from .evidence_evaluation import evaluate
        use_model = args.llm or args.llm_gate
        evaluate(cards, args.model, use_model, args.device, answer, LocalSelector,
                 OUT / "expanded_qwen" if use_model else OUT)
    else:
        if (args.llm or args.llm_gate) and args.retrieval:
            p.error("--llm uses the evaluated four-card hybrid shortlist. Omit --retrieval.")
        from .evidence_housing import OUT as HOUSING, load_cards
        from .evidence_interactive import InteractiveSearch
        housing = load_cards() if (HOUSING / "cards.json").is_file() else []
        selector = LocalSelector(args.model, args.device, gate_only=args.llm_gate) if (args.llm or args.llm_gate) else None
        search = InteractiveSearch(cards, housing, args.retrieval, selector)
        if args.operation=="serve":
            from .evidence_server import serve
            serve(args.port, search)
        elif args.question:
            print(json.dumps(search.ask(args.question, args.scope or "all"), indent=2, ensure_ascii=False))
        else: p.error("Supply a question for ask.")


if __name__=="__main__":
    main()
