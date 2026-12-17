"""Independent numerical integration and cross-engine panel tests."""

from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np
import pandas as pd
from scipy.integrate import solve_ivp
from scipy.optimize import brentq
import torch

from src import physical_thermal_mpc as thermal
from src.gpu_system_engines import arrow_result, cuda_result


class ContinuousTemperature(unittest.TestCase):
    def test_subhour_peak_and_power_limits(self):
        homes = pd.DataFrame(
            [
                dict(
                    R_oa=4.0,
                    R_am=1.2,
                    C_air=2.0,
                    C_mass=12.0,
                    P_rated=6.0,
                    setpoint_c=22.0,
                    gain_kw=0.3,
                    cop_slope=0.06,
                    opposite_electric_share=1.0,
                )
            ]
        )
        # The review's 1.5 kWh/degree room cannot tolerate 12 degrees of
        # forecast error under the design margin. Keep that rejection explicit.
        with self.assertRaisesRegex(ValueError, "robust comfort interval"):
            thermal.actuator_coefficients(homes.assign(C_air=1.5), "cpu")
        p = thermal.actuator_coefficients(homes, "cpu")
        for air, mass, q, t_out in [
            (1.4, 1.45, -6.0, 22.0),
            (1.2, 2.5, -2.5, 27.75),
            (-1.2, -2.5, 1.9, 16.25),
        ]:

            def ode(t, y):
                return [
                    ((t_out - 22 - y[0]) / 4 + (y[1] - y[0]) / 1.2 + 0.3 + q) / 2,
                    (y[0] - y[1]) / (1.2 * 12),
                ]

            sol = solve_ivp(
                ode,
                (0, 1),
                (air, mass),
                rtol=1.0e-12,
                atol=1.0e-13,
                method="DOP853",
                dense_output=True,
            )
            self.assertTrue(sol.success)
            y, z, u, out = (
                torch.tensor([a], dtype=torch.float64) for a in (air, mass, q, t_out)
            )
            next_y, next_z = thermal.physical_step(y, z, u, out, p)
            np.testing.assert_allclose(
                [next_y.item(), next_z.item()], sol.y[:, -1], atol=1.0e-10, rtol=0
            )
            excursion = thermal.interior_air_excursion(y, z, next_y, u, out, p).item()
            endpoints = max(abs(air), abs(next_y.item()))
            if mass == 1.45:
                self.assertAlmostEqual(excursion, endpoints, places=9)
            else:
                peak = brentq(lambda t: ode(t, sol.sol(t))[0], 0.0, 1.0)
                self.assertTrue(0.0 < peak < 1.0)
                self.assertGreater(excursion, endpoints + 1.0e-5)
                self.assertAlmostEqual(excursion, abs(sol.sol(peak)[0]), places=10)
            fine = np.max(np.abs(sol.sol(np.linspace(0, 1, 10001))[0]))
            self.assertAlmostEqual(excursion, fine, places=9)
        free = torch.linspace(-10.0, 10.0, 201, dtype=torch.float64)
        for sign in (1, -1):
            neutral = thermal.bounded_command(free, torch.zeros_like(free), p, sign)
            for value in (-0.75, 0.0, 0.75):
                controlled = thermal.bounded_command(
                    free, torch.full_like(free, value), p, sign
                )
                self.assertEqual(controlled.abs().max().item(), 6.0)
                # Neutral comfort service may require reverse-cycle operation.
                # A price offset cannot increase that opposite-season demand.
                self.assertTrue(
                    torch.all(
                        (-sign * controlled).clamp_min(0)
                        <= (-sign * neutral).clamp_min(0) + 1.0e-10
                    )
                )


class PanelReduction(unittest.TestCase):
    def test_decoded_columns_ignore_encoding_but_reject_swapped_homes(self):
        import pyarrow as pa
        import pyarrow.parquet as pq
        from src.annual_warehouse import decoded

        with TemporaryDirectory() as work:
            path = Path(work) / "part.parquet"
            raw = pa.table(
                {
                    "timestamp_utc": pa.array(
                        [0, 0, 1, 1], type=pa.timestamp("ns", tz="UTC")
                    ),
                    "household_id": pa.array([1, 2, 1, 2], type=pa.int32()),
                    "baseline_kwh": [0.023, 0.034, 0.033, 0.122],
                    "flexible_kwh": [0.0, 0.0, 0.0, 0.15],
                }
            )
            pq.write_table(raw, path, row_group_size=1, compression="snappy")
            prior = decoded(path, 2)
            pq.write_table(raw, path, row_group_size=4, compression="zstd")
            self.assertEqual(decoded(path, 3), prior)
            swapped = raw.set_column(
                1, "household_id", pa.array([2, 1, 1, 2], type=pa.int32())
            )
            pq.write_table(swapped, path)
            changed = decoded(path)
            self.assertEqual(
                [k for k in changed if prior[k] != changed[k]], ["household_id_sha256"]
            )
            pq.write_table(
                raw.set_column(3, "flexible_kwh", [pa.array([0.0, 0.0, 0.0, None])]),
                path,
            )
            with self.assertRaisesRegex(ValueError, "Null flexible"):
                decoded(path)

    def test_wh_rounding_and_invalid_parquet_offsets(self):
        with TemporaryDirectory() as d:
            root = Path(d)
            part = root / "month=7"
            part.mkdir()
            hours = pd.date_range("2018-07-01 04:00Z", periods=4, freq="h")
            base = np.array([32.7685, 65.5375, 1.0005, 32.7685001])
            frame = pd.DataFrame(
                dict(timestamp_utc=hours, baseline_kwh=base, flexible_kwh=base / 2)
            )

            def emit(values):
                values.to_parquet(part / "panel.parquet", index=False)

            emit(frame)
            expected = np.rint(np.column_stack([base, base / 2]) * 1000).astype(
                np.int64
            )
            self.assertFalse(
                np.array_equal(expected[:, 0], np.rint(base.astype(np.float32) * 1000))
            )
            methods = [arrow_result]
            if torch.cuda.is_available():
                methods.append(cuda_result)
            for threaded in [False, True]:
                for method in methods:
                    result, _ = method(root, "all_months", hours, threaded=threaded)
                    np.testing.assert_array_equal(
                        result[["baseline_wh", "flexible_wh"]].values, expected
                    )
                    self.assertTrue(result.homes.eq(1).all())
            for invalid in [
                hours[0] - pd.Timedelta(hours=1),
                hours[0] + pd.Timedelta(minutes=30),
                hours[-1] + pd.Timedelta(hours=1),
            ]:
                bad = frame.copy()
                bad.loc[0, "timestamp_utc"] = invalid
                emit(bad)
                for method in methods:
                    with self.assertRaisesRegex(ValueError, "off-grid"):
                        method(root, "all_months", hours)


class TariffRunCoverage(unittest.TestCase):
    def test_omitted_trial_is_detected(self):
        from unittest.mock import patch
        from src import gpu_system_benchmark as bench

        with TemporaryDirectory() as folder, patch.object(bench, "OUT", Path(folder)):
            root = Path(folder)
            trials = [root, root / "a100", root / "a100/matched100k", root / "l4"]
            for trial in trials[:-1]:
                trial.mkdir(parents=True, exist_ok=True)
                for name in ("engine_metadata.json", "summary.csv"):
                    (trial / name).touch()
            with self.assertRaisesRegex(ValueError, "l4"):
                bench.trial_directories(root)
            self.assertEqual(bench.trial_directories(trials[1]), [trials[1]])
            trials[-1].mkdir()
            (trials[-1] / "engine_metadata.json").touch()
            (trials[-1] / "summary.csv").touch()
            self.assertEqual(bench.trial_directories(root), trials)

    def test_one_reference_checks_every_directory_and_engine(self):
        from unittest.mock import patch
        from src import gpu_tariff_benchmark as bench

        # A single date and small panel, with the same schema as the hardware trials.
        truth = np.arange(8, dtype=np.float64).reshape(1, 2, 4)
        truth.flags.writeable = False
        scopes = (("2018-07-01", slice(0, 2), 2, (9,), (0,)),)
        frame = pd.DataFrame(truth[0], columns=bench.MEASURED).assign(
            homes=100,
            candidate=0,
            hour=[0, 1],
            witness_row=9,
            selected_candidate=0,
            date="2018-07-01",
        )
        with (
            TemporaryDirectory() as work,
            patch.object(bench, "SIZES", (100,)),
            patch.object(bench, "CANDIDATES", 1),
            patch.object(
                bench, "_tariff_reference", return_value=(truth, scopes)
            ) as mock,
        ):
            runs = [Path(work) / name for name in ("first", "second")]
            for trial in runs:
                trial.mkdir()
                for engine in bench.CHECK_ENGINES:
                    frame.to_parquet(
                        trial / f"tariff_{engine}_100.parquet", index=False
                    )
                    pd.DataFrame(
                        [
                            dict(
                                homes=100,
                                engine=engine,
                                workload="tariff_optimization",
                                query="daily_tariff_grid",
                                candidates=1,
                                days=1,
                                schedules=100,
                                rows=200,
                                warm_seconds=2.0,
                                warm_kernel_seconds=1.0,
                                cold_seconds=3.0,
                                peak_rss_mib=4.0,
                                cold_transfer_seconds=0.25,
                                peak_vram_mib=3.0,
                                schedules_per_second=50.0,
                                rows_per_second=100.0,
                            )
                        ]
                    ).to_csv(trial / f"tariff_{engine}.csv", index=False)
            with self.assertRaisesRegex(ValueError, "distinct"):
                bench.check_tariff_runs([runs[0], runs[1] / ".." / "first"])
            with self.assertRaisesRegex(ValueError, "distinct"):
                bench.check_tariff_runs([])
            with patch("builtins.print"):
                reports = bench.check_tariff_runs(iter(runs))
            mock.assert_called_once_with()
            self.assertEqual([len(df) for df in reports], [2, 2])
            changed = frame.copy()
            changed.loc[1, "witness_outbound_kwh"] += 1e-4
            changed.to_parquet(
                runs[-1] / "tariff_cuda_tensor_engine_100.parquet", index=False
            )
            with patch("builtins.print"), self.assertRaises(AssertionError):
                bench.check_tariff_runs(runs)
            self.assertEqual(mock.call_count, 2)
            np.testing.assert_equal(truth[0], frame[list(bench.MEASURED)].values)
