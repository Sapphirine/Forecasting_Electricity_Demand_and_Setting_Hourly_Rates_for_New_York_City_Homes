"""Independent ridge replay, fixed-forecast pooling control and calendar sensitivities.
Run from final_project. All outputs are local to this revision.
"""

from pathlib import Path
from functools import lru_cache
import sys
import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from src.inference import block_starts
from src import mfred  # noqa: E402
from src.mfred_hierarchy import prepare_inputs  # noqa: E402
from src.mfred_hierarchy_scaling import rosters, METER_FEATURES  # noqa: E402
from src.mfred_data import GROUPS, TZ  # noqa: E402

OUT = Path(__file__).resolve().parent / "results"
OUT.mkdir(exist_ok=True)
BASE = ROOT / "outputs/mfred_hierarchy"


@lru_cache(None)
def weights(n, b=7, seed=6893):
    """First row is the realized sample. Other rows resample paired calendar days."""
    starts = block_starts(int(n), b, seed=seed)
    idx = (starts[:, :, None] + np.arange(b)).reshape(len(starts), -1)[:, :n]
    return np.vstack([np.ones(n)] + [np.bincount(x, minlength=n) for x in idx])


def stats(**kw):
    out = {}
    for k, x in kw.items():
        lo, hi = np.quantile(x[1:], [0.025, 0.975])
        out.update({k: x[0], k + "_lo": lo, k + "_hi": hi})
    return out


def daily(x, c, n):
    return np.bincount(c, weights=x, minlength=n)


def run():
    panel, market, w, common, split = prepare_inputs()
    idx = panel.index
    yr = idx.tz_convert(TZ).year
    cols = [g + "_kwh" for g in GROUPS]
    members = rosters()
    pd.testing.assert_frame_equal(members, pd.read_csv(BASE / "scaling_members.csv"))
    checks = []
    recorded = pd.read_csv(BASE / "scaling_validation.csv")
    reference = recorded.query("selected").set_index(["portfolio_id", "arm"])
    validation = recorded.set_index(["portfolio_id", "arm", "alpha"]).sort_index()
    assert len(validation) == 786 and len(reference) == 262
    ref_daily = pd.read_parquet(BASE / "scaling_daily.parquet").set_index(
        ["portfolio_id", "local_date"]
    )
    # Recompute group-specific features and train standardized ridge using sklearn.
    series = panel[cols].copy()
    series.columns = GROUPS
    series["sum"] = series.sum(axis=1, min_count=26)
    series["grand"] = panel.actual_kwh
    features = {
        g: mfred.features(series[g], market, strict_cutoff=True)["history"]
        for g in series
    }
    shared = features["grand"].drop(columns=METER_FEATURES).values
    lags = np.stack([features[g][METER_FEATURES].values for g in series], axis=-1)
    wm = w["point"].values
    output = []
    contrasts = []
    stress = []
    support = []
    influence = []
    for year, rule in [
        (2022, "selected"),
        (2020, "fixed"),
        (2021, "fixed"),
        (2022, "fixed"),
    ]:
        test = common & (yr == year)
        cutoff = market.loc[yr == year, "decision_utc"].min()
        fit = common & (yr < year) & (idx + mfred.HOUR < cutoff)
        ti = idx[test]
        m = market.loc[test]
        s = (m.rt_usd_mwh - m.da_usd_mwh).to_numpy()
        dates = pd.date_range(f"{year}-01-01", f"{year}-12-31")
        n = len(dates)
        codes = dates.get_indexer(ti.tz_convert(TZ).tz_localize(None).normalize())
        obs = series.loc[test]

        def d(x):
            return daily(x, codes, n)

        support.append(
            dict(
                year=year,
                rule=rule,
                fit=fit.sum(),
                test=test.sum(),
                eligible_days=(d(np.ones(len(s))) > 0).sum(),
                valid=series.grand[yr == year].count(),
                mwh=obs.grand.sum() / 1000,
                rounded_kwh=(obs["sum"] - obs.grand).abs().max(),
            )
        )
        if rule == "selected":
            np.testing.assert_array_equal(fit, split["refit"])
            t = split["train"]
            val = split["validation"]
        pred = {}

        def forecast(pid, channels):
            inds = series.columns.get_indexer(channels)
            y = series[channels].sum(axis=1, min_count=len(channels)).values
            h = np.column_stack([shared, lags[:, :, inds].sum(axis=2)])
            qs = []
            for arm, x in [("history", h), ("weather", np.column_stack([h, wm]))]:

                def predict(mask, targets, alpha):
                    scaler = StandardScaler().fit(x[mask])
                    mdl = Ridge(alpha=alpha).fit(scaler.transform(x[mask]), y[mask])
                    return np.maximum(0.0, mdl.predict(scaler.transform(x[targets])))

                alpha = 100.0
                if rule == "selected":
                    options = (1.0, 100.0, 1000.0)
                    maes = [np.mean(abs(predict(t, val, a) - y[val])) for a in options]
                    alpha = options[np.argmin(maes)]
                    saved = reference.loc[(pid, arm)]
                    if channels != ["sum"]:
                        full = validation.loc[(pid, arm)].reindex(list(options))
                        np.testing.assert_allclose(
                            maes, full.validation_mae_kwh, atol=1e-8, rtol=0
                        )
                        assert alpha == saved.alpha
                        np.testing.assert_allclose(
                            min(maes), saved.validation_mae_kwh, atol=1e-8
                        )
                q = predict(fit, test, alpha)
                if rule == "selected" and channels != ["sum"]:
                    r = ref_daily.loc[pid].reindex(dates)
                    checks.append(
                        dict(
                            portfolio=pid,
                            arm=arm,
                            max_validation_mae_kwh_gap=np.max(
                                np.abs(np.array(maes) - full.validation_mae_kwh.values)
                            ),
                            max_daily_error_kwh_gap=np.max(
                                abs(d(abs(y[test] - q)) - r[arm + "_abs_kwh"].values)
                            ),
                            max_daily_cost_usd_gap=np.max(
                                abs(
                                    d((m.rt_usd_mwh.values * y[test] - s * q) / 1000)
                                    - r[arm + "_cost_usd"].values
                                )
                            ),
                        )
                    )
                    np.testing.assert_allclose(
                        d(abs(y[test] - q)), r[arm + "_abs_kwh"], atol=1e-7
                    )
                    np.testing.assert_allclose(
                        d((m.rt_usd_mwh.values * y[test] - s * q) / 1000),
                        r[arm + "_cost_usd"],
                        atol=1e-7,
                    )
                qs.append(q)
            return np.column_stack([y[test], *qs])

        def scores(value):
            e, h, a = value.T
            return np.stack(
                [
                    e,
                    abs(e - h),
                    abs(e - a),
                    s * (a - h),
                    a - h,
                    abs(a - h),
                    abs(s * (a - h)),
                ],
                axis=1,
            )

        for k, rows in members.groupby("groups"):
            if rule == "fixed" and k not in (1, 26):
                continue
            direct = []
            pooled = []
            for r in rows.itertuples():
                names = r.members.split()
                f = forecast(r.portfolio_id, names if k < 26 else ["grand"])
                if k == 1:
                    pred[names[0]] = f
                direct.append(scores(f))
                pooled.append(scores(sum(pred[g] for g in names)))
            a = np.mean(direct, axis=0)
            b = np.mean(pooled, axis=0)
            if k == 1:
                base = a.copy()
            np.testing.assert_allclose(
                b[:, [0, 3, 4]], base[:, [0, 3, 4]] * k, atol=1e-6
            )
            for method, z in [("direct", a), ("sum", b)]:
                zz = np.column_stack([d(x) for x in z.T])
                u, h, wth, v, delta, absdelta, absv = (weights(n) @ zz).T
                gain = 100 * (h - wth) / u
                value = v / u
                if k == 1:
                    gain0 = gain
                    v0 = value
                output.append(
                    dict(
                        year=year,
                        rule=rule,
                        method=method,
                        size=15 * k,
                        **stats(
                            history=100 * h / u,
                            weather=100 * wth / u,
                            gain=gain,
                            value=value,
                            gain_change=gain - gain0,
                            value_change=value - v0,
                        ),
                    )
                )
                if k == 26 and method == "direct":
                    file = pd.DataFrame(
                        dict(
                            timestamp_utc=ti,
                            energy=f[:, 0],
                            spread=s,
                            history=f[:, 1],
                            weather=f[:, 2],
                            sum_history=sum(x[:, 1] for x in pred.values()),
                            sum_weather=sum(x[:, 2] for x in pred.values()),
                            sum_energy=obs["sum"].values,
                        )
                    )
                    file.to_parquet(OUT / f"hourly_{year}_{rule}.parquet", index=False)
            if k != 26:
                continue
            for block in (7, 14, 28):

                def calc(x):
                    u, h, a, v, *_ = (
                        weights(n, block) @ np.column_stack([d(xi) for xi in x.T])
                    ).T
                    return 100 * h / u, 100 * a / u, v / u

                h0, a0, v0 = calc(base)
                hs, ass, vs = calc(b)
                hd, ad, vd = calc(a)
                np.testing.assert_allclose(v0, vs, atol=1e-10)
                scale = (hd - ad) - (h0 - a0)
                cancel = (hs - ass) - (h0 - a0)
                refit = (hd - ad) - (hs - ass)
                shift = vd - vs
                contrasts.append(
                    dict(
                        year=year,
                        rule=rule,
                        block=block,
                        **stats(
                            scale=scale,
                            cancel=cancel,
                            refit=refit,
                            shift=shift,
                            cancel_H=h0 - hs,
                            cancel_W=a0 - ass,
                            h_advantage=hs - hd,
                            w_advantage=ass - ad,
                            fee10=shift + 0.1 * scale,
                        ),
                    )
                )
            if rule == "selected":
                unrounded = scores(forecast(r.portfolio_id, ["sum"]))

                def raw(x):
                    return (x[:, 1].sum() - x[:, 2].sum()) * 100 / x[:, 0].sum(), x[
                        :, 3
                    ].sum() / x[:, 0].sum()

                for label, mask in [
                    ("all", np.ones(len(s), bool)),
                    (
                        "complete",
                        d(np.ones(len(s)))[codes]
                        == pd.Series(
                            1,
                            index=idx[yr == year]
                            .tz_convert(TZ)
                            .tz_localize(None)
                            .normalize(),
                        )
                        .groupby(level=0)
                        .sum()
                        .values[codes],
                    ),
                    ("exclude_top_1pct_abs_spread", abs(s) < np.quantile(abs(s), 0.99)),
                ] + [
                    (f"omit_{j:02}", ti.tz_convert(TZ).month != j) for j in range(1, 13)
                ]:
                    gh, vh = raw(base[mask])
                    ga, va = raw(a[mask])
                    gu, vu = raw(unrounded[mask])
                    stress.append(
                        dict(
                            selection=label,
                            hours=mask.sum(),
                            gain15=gh,
                            value15=vh,
                            gain390=ga,
                            value390=va,
                            delta_gain=ga - gh,
                            delta_value=va - vh,
                            alt_gain=gu,
                            alt_value=vu,
                        )
                    )
                for label, z in [
                    ("group_sum", b),
                    ("direct", a),
                    ("difference", a - b),
                ]:
                    usd = z[:, 3] / 1000
                    u = a[:, 0].sum() / 1000
                    influence.append(
                        dict(
                            method=label,
                            net=usd.sum(),
                            positive=usd[usd > 0].sum(),
                            negative=usd[usd < 0].sum(),
                            energy=u,
                            mean_product=s.mean() * z[:, 4].sum() / 1000,
                            covariance=usd.sum() - s.mean() * z[:, 4].sum() / 1000,
                            best_day=dates[d(usd).argmax()],
                            best_usd=d(usd).max(),
                            worst_day=dates[d(usd).argmin()],
                            worst_usd=d(usd).min(),
                            mean_abs_order_change_kwh=abs(z[:, 4]).mean(),
                            corr=np.corrcoef(s, z[:, 4])[0, 1],
                        )
                    )
    for name, rows in [
        ("scales", output),
        ("contrasts", contrasts),
        ("stress", stress),
        ("support", support),
        ("influence", influence),
    ]:
        table = pd.DataFrame(rows)
        table.to_csv(OUT / (name + ".csv"), index=False)
        print(name, table.round(5).to_string(index=False))
    assert len(checks) == 262
    pd.DataFrame(checks).to_csv(OUT / "replay_gaps.csv", index=False)


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        run()
