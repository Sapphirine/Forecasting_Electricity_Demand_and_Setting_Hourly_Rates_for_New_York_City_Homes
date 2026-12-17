"""Metadata-constrained grey-box parameters fitted to May 2018 end uses.

Resistance is K/kW, effective capacitance is kWh/K, and P_rated is kW of
delivered heat. The RC topology follows Bacher & Madsen (2011). Electricity
and delivered-heat histories constrain a weather response, but do not identify
two indoor states separately. Geometry and mass-class priors close the model.
"""
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
TZ = "America/New_York"
START = pd.Timestamp("2018-05-01", tz=TZ).tz_convert("UTC")
END = pd.Timestamp("2018-06-01", tz=TZ).tz_convert("UTC")
MAY_HOURS = pd.date_range(START, END, inclusive="left", freq="h", name="timestamp_utc")


def may_hours(path):
    frame = pd.read_parquet(path, filters=[("timestamp_utc", ">=", START), ("timestamp_utc", "<", END)])
    if "timestamp_utc" in frame:
        frame = frame.set_index("timestamp_utc")
    pd.testing.assert_index_equal(frame.index, MAY_HOURS)
    return frame


def metadata_priors(meta, mode):
    area = meta["in.sqft"].to_numpy(dtype=float) * 0.09290304
    year = meta["in.vintage"].str.extract(r"(\d{4})")[0].astype(int).to_numpy()
    year[meta["in.vintage"].eq("<1940")] = 1930
    large = meta["in.geometry_building_type_recs"].eq("Multi-Family with 5+ Units").to_numpy(dtype=bool)
    multi = meta["in.geometry_building_type_recs"].eq("Multi-Family with 2 - 4 Units").to_numpy(dtype=bool)
    masonry = meta["in.geometry_wall_type"].isin(["Brick", "Concrete"]).to_numpy(dtype=bool)
    attached = meta["in.geometry_building_type_recs"].eq("Single-Family Attached").to_numpy(dtype=bool)
    exposure = np.select([large, multi, attached], [0.62, 0.81, 0.9], default=1.0)
    # Effective area-normalized envelope loss and lower exposure for shared walls.
    vintage = np.clip(1.20 - 0.005 * (year - 1930), 0.7, 1.2)
    g0 = area * 0.0018 * exposure * vintage
    if mode == "heating":
        g0 *= 0.85  # Upgrade 12 includes a light envelope retrofit.
    setpoint = (meta[f"in.{mode}_setpoint"].str.rstrip("F").to_numpy(dtype=float) - 32) * 5 / 9
    room_ac = meta["in.hvac_cooling_type"].eq("Room AC").to_numpy(dtype=bool)
    slope0 = 0.05 + 0.012 * room_ac if mode == "cooling" else 0.06 + 0.008 * (1 - exposure)
    return pd.DataFrame(dict(area_m2=area, year=year, large=large, masonry=masonry, exposure=exposure,
                             room_ac=room_ac, g0=g0, setpoint_c=setpoint, slope0=slope0), index=meta.index)


def fit_enduses(prior, weather, electric, thermal, mode):
    """Fit positive weather-response conductance, gain and response time to delivered heat."""
    p = prior.loc[thermal.columns]
    temperature = weather.to_numpy()[:, None]
    e = electric.loc[:, p.index].to_numpy(dtype=float)
    heat = thermal.to_numpy(dtype=float)
    if not (np.isfinite(heat).all() and np.isfinite(e).all() and np.isfinite(temperature).all()):
        raise ValueError("Incomplete May calibration inputs")
    g0 = p.g0.to_numpy()
    setpoint = p.setpoint_c.to_numpy()
    # Fit a bounded COP curve against hourly delivered thermal kWh and electric
    # kWh. The intercept is fixed by the simulator; weak regularization keeps
    # the metadata slope when the equipment was idle or the curve saturated.
    prior_slope = p.slope0.to_numpy()
    slopes = np.linspace(0.03, 0.10, 29)
    slope_loss = []
    for slope in slopes:
        if mode == "cooling":
            cop = np.clip(3.8 - slope * np.maximum(temperature - 22., 0.), 1.9, 4.2)
        else:
            cop = np.clip(2.6 + slope * temperature, 1.15, 3.9)
        slope_loss.append(np.mean((e * cop - heat) ** 2, axis=0) + 0.3 * (slope - prior_slope) ** 2)
    fitted = pd.DataFrame(index=p.index)
    fitted["cop_slope"] = slopes[np.argmin(slope_loss, axis=0)]

    # Grid search positive internal-gain equivalents and lagged outdoor
    # temperature. The scalar least-squares slope is the effective UA. Shrink
    # toward construction priors where mild May conditions weakly excite heating.
    best = np.full(len(p), np.inf)
    conductance = g0.copy()
    offset = np.full(len(p), 3.)
    lag = np.full(len(p), 6.)
    side = 1 if mode == "cooling" else -1
    for half_life in (1, 3, 6, 12, 18):
        smoothed = weather.ewm(halflife=half_life, adjust=False).mean().to_numpy()[:, None]
        for delta in np.arange(0.0, 8.5, 0.5):
            drive = np.maximum(0, side * (smoothed - setpoint + delta))
            ua = (np.mean(drive * heat, axis=0) + g0) / (np.mean(drive ** 2, axis=0) + 1.)
            ua = np.clip(ua, 0.3 * g0, 3.5 * g0)
            loss = np.mean((ua * drive - heat) ** 2, axis=0) + (ua - g0) ** 2
            loss += (0.12 * g0 * (delta - 3)) ** 2 + (0.015 * g0 * (half_life - 6)) ** 2
            better = loss < best
            conductance[better] = ua[better]
            offset[better] = delta
            lag[better] = half_life
            best = np.minimum(best, loss)
    fitted["g_relative"] = conductance / g0
    fitted["gain_offset_c"] = offset
    fitted["response_h"] = lag
    fitted["rated_relative"] = np.quantile(heat, 0.995, axis=0) / g0
    return fitted


def parameters(mode, *, root=ROOT, citywide=False, include_fitted=False):
    """Return fitted parameters by ResStock ID for cooling or upgrade-12 heating."""
    if mode not in {"cooling", "heating"}:
        raise ValueError("Use cooling or heating")
    data = Path(root) / "data"
    thermal_dir = data / "thermal"
    metadata = pd.read_parquet(thermal_dir / "dwelling_metadata.parquet")
    forecast = may_hours(data / "weather/day_ahead.parquet")
    if not (forecast.assumed_available_utc < forecast.decision_utc).all():
        raise ValueError("May weather unavailable at the procurement cutoff")
    weather = forecast.forecast_temp_c
    electric_file = "household_cooling.parquet" if mode == "cooling" else "upgrade12_household_heating.parquet"
    if citywide and mode == "heating":
        electric = may_hours(thermal_dir / "bilevel/may_heat_kwh.parquet")
        thermal = may_hours(thermal_dir / "bilevel/may_heat_kwhth.parquet")
    else:
        electric = may_hours(thermal_dir / electric_file)
        thermal = may_hours(thermal_dir / f"may_{mode}_thermal_kwh.parquet")
    if set(electric.columns) != set(thermal.columns):
        raise ValueError("Household electric and thermal IDs differ")
    if mode == "heating":
        metadata = metadata.loc[thermal.columns]
    prior = metadata_priors(metadata, mode)
    equipped = (metadata["in.hvac_cooling_type"].ne("None").to_numpy(dtype=bool) if mode == "cooling"
                else np.ones(len(metadata), dtype=bool))
    if citywide and mode == "heating":
        direct = pd.concat([
            fit_enduses(prior, weather, electric.iloc[:, j:j + 256], thermal.iloc[:, j:j + 256], mode)
            for j in range(0, thermal.shape[1], 256)
        ])
    else:
        direct = fit_enduses(prior, weather, electric, thermal, mode)
    if mode == "cooling":
        # Secondary portfolios have whole-home May demand. Transfer coefficients
        # conditioned on their own hot/mild same-clock contrast and construction.
        contrast = pd.read_parquet(thermal_dir / "may_load_weather_contrast.parquet")
        x = prior.join(contrast, how="left", validate="one_to_one")
        features = x[["area_m2", "year", "exposure", "masonry", "room_ac", "setpoint_c", "may_hot_mild_kw", "may_mean_kw"]]
        ids = direct.index.intersection(metadata.index[equipped])
        model = make_pipeline(StandardScaler(), Ridge(alpha=12.))
        model.fit(features.loc[ids], direct.loc[ids])
        # Keep transfer within the observed support of each predictor. Large
        # dwellings still scale via their physical floor area in the RC priors.
        supported = features.clip(lower=features.loc[ids].min(), upper=features.loc[ids].max(), axis=1)
        fitted = pd.DataFrame(model.predict(supported), index=prior.index, columns=direct.columns)
        fitted = fitted.clip(lower=direct.loc[ids].min(), upper=direct.loc[ids].max(), axis=1)
        fitted.loc[direct.index] = direct
    else:
        fitted = direct.loc[prior.index]

    g = prior.g0 * fitted.g_relative
    # Effective mass classes use floor-area priors of 110/165/260 kJ/(m² K)
    # for light/intermediate/heavy construction (ISO 13790). Fast furnishings
    # contribute to the effective air node. May response times scale storage.
    mass_kj_m2k = np.select([prior.masonry & prior.large, prior.masonry | prior.large],
                             [260., 165.], default=110.)
    inertia = np.sqrt((6. + fitted.response_h) / 12.)
    mass = prior.area_m2 * mass_kj_m2k / 3600. * inertia
    air = np.maximum(prior.area_m2 * 0.010 * inertia, g / 0.09)
    exchange = mass / (6. + fitted.response_h)
    # Inferred design capacity includes a 50-K envelope lift plus a 3 K/h
    # recovery reserve. Neither this reserve nor node temperatures were metered.
    rated = np.maximum(prior.g0 * fitted.rated_relative, 50. * g + 3. * air)
    frame = pd.DataFrame(dict(R_oa=1. / g, R_am=1. / exchange, C_air=air, C_mass=mass,
                              P_rated=np.where(equipped, rated, 0.), cop_slope=fitted.cop_slope,
                              setpoint_c=prior.setpoint_c, gain_kw=fitted.gain_offset_c * g,
                              equipped=equipped), index=prior.index)
    if include_fitted:
        frame["fitted_kw"] = np.where(equipped, prior.g0 * fitted.rated_relative, 0.)
    if not np.isfinite(frame.to_numpy(dtype=float)).all() or not frame.index.is_unique:
        raise ValueError("Invalid thermal parameter fit")
    return frame
