"""Read the primary comparisons directly from the frozen run."""
from pathlib import Path
import json
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
O = ROOT / "outputs"
AUTHORS = "Calvin Chou, Rayna Liu, and Grace Yao"
TITLE = "Weather-Informed Electricity Pricing for Residential Demand Management in New York City"
TARIFFS = {"flat":"Flat", "tou":"Time of use", "wholesale":"Capped wholesale", "no_peak":"Cost only", "optimized":"Peak-aware search"}


class Study:
    def __init__(self):
        self.metrics = pd.read_csv(O / "forecast/metrics.csv").set_index(["target", "family", "inputs"])
        self.config = json.loads((O / "forecast/run.json").read_text())
        self.family = self.config["portfolio_kwh"]["chosen_family"]
        self.s = pd.read_csv(O / "policy/summary.csv").set_index(["forecast", "policy", "response", "allowance"])
        self.b = pd.read_parquet(O / "policy/household_monthly.parquet")
        self.params = json.loads((O / "policy/parameters.json").read_text())
        self.ci = pd.read_csv(O / "policy/paired_daily_ci.csv").set_index(["policy", "metric"])
        self.regime = pd.read_csv(O / "policy/by_weather.csv").set_index(["forecast","policy","response","weather_class"])
        self.d = pd.read_csv(O / "policy/daily.csv")
        self.p = pd.read_parquet(O / "forecast/predictions.parquet").set_index("timestamp_utc")
        self.n = self.summary("no_weather")
        self.w = self.summary("weather")
        self.mw = self.metric("weather")
        self.mn = self.metric("no_weather")
        self.improvement = (1 - self.mw.mae/self.mn.mae)*100
        self.saving = self.n.cost_usd - self.w.cost_usd
        self.flatgap = self.summary("no_weather","flat").cost_usd - self.summary("weather","flat").cost_usd

    def summary(self, forecast="weather", policy="optimized", response="standard", allowance=0.02):
        return self.s.loc[(forecast,policy,response,allowance)]

    def metric(self, inputs, family=None, target="portfolio_kwh"):
        return self.metrics.loc[(target, family or self.family, inputs)]

    def bills(self):
        return self.b.query("forecast == 'weather' and policy == 'optimized' and response == 'standard' and allowance == 0.02").copy()
