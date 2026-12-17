"""Build the 2018 controls, GCP score summary and historical Zone J illustration.

The three 24-hour profiles below are manually specified, energy-neutral scenarios.
They preserve the previous demo's assumed magnitudes, independent of the fitted
2018 thermostats. A 100% share means applying the entire illustrative shift.
Use unrounded historical market rows, the archived 15% graph orders and that
experiment's $1 per MWh moved fee. The former demo charged both the hour
removed and the hour added. Its two values are retained only for its audit.
"""
if not __debug__:
    raise RuntimeError("This command needs assertion checks. Disable Python optimization.")

from pathlib import Path
import json

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
REVIEW = ROOT / "outputs/gcp_review"
TZ = "America/New_York"
# Change in hourly load (MW) = scenario scale × signed shape × selected share.
PROFILES = {
    "summer": (293.3, [
        .286662, .346667, .406667, .466667, .506667, .506667,
        .446667, .386667, .346667, .326667, .346667, .326667,
        .146667, -.25, -.55, -.8, -.95, -1., -.85, -.6, -.3, -.05, .176667, .326667]),
    "winter": (330.4, [
        .35, .55, .75, .9, .95, .65, -.85, -1., -.9, -.6, -.2, .05,
        .15, .2, .22, .1, -.3, -.45, -.4, -.25, -.05, .04, .04, .05]),
    "mild": (95., [
        .141544, .161538, .181538, .201538, .201538, .181538,
        -.05, -.1, -.08, .101538, .141538, .161538, .141538,
        -.06, -.15, -.25, -.32, -.35, -.3, -.2, -.1, .081538, .121538, .141538]),
}


def market_days():
    source = "outputs/multizone_nyiso/stgat_dfl_johnsons_su_cvar/purchases.parquet"
    buys = pd.read_parquet(ROOT / source).set_index("timestamp_utc").sort_index()
    buys = buys[(buys.reference_purchase == "archived_combined") & (buys.cap == .15)]
    data = pd.read_parquet(ROOT / "data/forecast_upgrade/context.parquet")
    summary = pd.read_csv(ROOT / source.replace("purchases.parquet", "settlement.csv"))
    ref = summary[(summary.period == "2022_2026_pooled") &
                  (summary.reference_purchase == "archived_combined") & (summary.cap == .15)].iloc[0]
    delta = buys.purchase_mwh - buys.baseline_mwh
    spread = (data.rt_usd_mwh - data.da_usd_mwh).loc[buys.index]
    np.testing.assert_allclose([(delta * spread - delta.abs() / 2).sum(), delta.abs().sum() / 2],
                               [ref.net_saving_usd, ref.friction_usd], rtol=0, atol=1e-6)
    dates = buys.index.tz_convert(TZ).strftime("%Y-%m-%d")
    expected = pd.read_csv(REVIEW / "extras/demo_days.csv")
    days = {}
    for (day, season), rows in expected.groupby(["date", "season"], sort=False):
        s = buys[dates == day].join(data, validate="one_to_one")
        assert len(s) == 24
        scale, shape = PROFILES[season]
        shift = np.array(shape) * scale
        assert abs(shift.sum()) < 1e-6
        da, rt, load = s.da_usd_mwh, s.rt_usd_mwh, s.zone_load_mw
        base, graph = s.baseline_mwh, s.purchase_mwh
        fee = (graph - base).abs().sum() / 2
        graph_value = ((graph - base) * (rt - da)).sum() - fee
        rt_value = -shift @ rt
        for row in rows.itertuples():
            np.testing.assert_allclose(
                [graph_value, rt_value * row.share, graph_value + rt_value * row.share,
                 load.max() - (load + shift * row.share).max()],
                [row.graph_usd + fee, row.shift_rt_usd, row.fixed_order_scenario_usd + fee, row.peak_cut_mw],
                atol=1e-6, rtol=0)
        local = s.index.tz_convert(TZ)
        days[day] = dict(
            label=f"{local[0]:%b %d, %Y} · {season} · RT peak ${rt.max():,.0f}/MWh",
            season=season, hours=local.strftime("%H:%M").tolist(),
            load_mw=load.tolist(), base_buy_mw=base.tolist(), graph_buy_mw=graph.tolist(),
            da_usd_mwh=da.tolist(), rt_usd_mwh=rt.tolist(), graph_saving_usd=graph_value, fee_usd=fee,
            archived_audit=dict(double_fee_usd=round(graph_value - fee),
                                day_ahead_shift_usd=round(-shift @ da)),
            shifted_mwh_full=shift.clip(min=0).sum(),
            max_city_cut_mw=scale, shift_shape=shape)
    return days


def build():
    def read(name):
        return pd.read_csv(REVIEW / (name + ".csv"))

    data = dict(defaultDay="2026-07-02", days=market_days())
    forecasts = read("forecasts/scores")
    forecasts = forecasts[(forecasts.reference == "neural_combined") &
                          (forecasts.model.isin(["operator_mw", "neural_combined", "blend"]))]
    buys = read("policy/summary")
    buys = buys[(buys.anchor == "blend") & (buys.policy.isin(["single5", "graph5"]))]
    data["periods"] = {}
    for period, name in [("historical", "historical_2022_2026_10"), ("2026-Jan-Oct", "historical_2026_01_10"),
                         ("2026-Nov", "fresh_2026_11")]:
        f = forecasts[forecasts.period == name].set_index("model")
        b = buys[buys.period == period].set_index("policy")
        data["periods"][period] = dict(
            hours=int(f.at["blend", "hours"]), days=int(f.at["blend", "days"]),
            mae=f.mae_mw.to_dict(), gain=f.loc["blend", ["gain_mw", "gain_lo", "gain_hi"]].tolist(),
            savings=b[["net_saving", "ci_lo", "ci_hi"]].to_dict("index"))
    text = json.dumps(data, separators=(",", ":"), allow_nan=False, ensure_ascii=True)
    (ROOT / "dashboard/data/today2026.js").write_text("window.TODAY_2026=" + text + ";\n")
    print("Rebuilt historical market days, matched thermostat controls and Zone J results.")


if __name__ == "__main__":
    build()
