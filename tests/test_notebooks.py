"""Offline notebook checks. No training, provisioning, installs or uploads."""

from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch
import json
import os
import unittest

from colab_plus import notebook_run as study, pack_bundle as packing


class ExperimentNotebooks(unittest.TestCase):
    def test_cells_parse_and_never_contain_saved_output(self):
        for parent in ["scripts", "colab_plus"]:
            path = study.ROOT / parent / "EECS6893_Colab_Plus_GPU_Experiments.ipynb"
            data = json.loads(path.read_text())
            self.assertEqual(data["nbformat"], 4)
            self.assertGreaterEqual(len(data["cells"]), 8)
            for i, cell in enumerate(data["cells"]):
                if cell["cell_type"] == "code":
                    self.assertEqual(cell["outputs"], [])
                    self.assertIsNone(cell["execution_count"])
                    compile("".join(cell["source"]), f"{parent}/cell{i}", "exec")

    def test_published_checks_and_optional_fits_have_disjoint_outputs(self):
        with patch.object(study.subprocess, "run") as call, patch("builtins.print"):
            for letter in study.REPLAY:
                study.check(letter)
                self.assertIn("--check", call.call_args.args[0])
                self.assertTrue(call.call_args.kwargs["check"])
                self.assertEqual(
                    call.call_args.kwargs["env"]["CUDA_VISIBLE_DEVICES"], ""
                )
        with (
            TemporaryDirectory() as root,
            patch.object(study, "ROOT", Path(root)),
            patch.object(study.Command, "run") as invoke,
            patch("builtins.print"),
        ):
            for name in study.EXPERIMENTS:
                pilot = study.experiment(name)
                full = study.experiment(name, pilot=False)
                self.assertNotEqual(pilot, full)
                fits = study.plan(name, full, device="cuda", pilot=False)
                self.assertEqual(fits[0].args + ("--check",), fits[1].args)
                self.assertIn(str(full), fits[0].args)
                self.assertIn(
                    "--smoke",
                    study.plan(name, pilot, device="cuda", pilot=True)[0].args,
                )
                self.assertTrue(full.is_relative_to(Path(root) / "build"))
            self.assertEqual(invoke.call_count, 15)
            self.assertFalse((Path(root) / "outputs").exists())
            with self.assertRaises(ValueError):
                study.experiment("../outside")
            with self.assertRaises(ValueError):
                study.experiment("B", timeout=-1)
            with self.assertRaisesRegex(ValueError, "CUDA"):
                study.plan("E", full, device="cpu", pilot=True)

    def test_input_tar_is_reproducible_and_excludes_unlisted_files(self):
        with TemporaryDirectory() as root:
            root = Path(root)
            included = root / "p.py"
            ignored = root / "another.py"
            included.write_bytes(b"pass\n")
            ignored.write_bytes(b"unlisted")
            files = {"src/p.py": included}
            path = root / "inputs.tar.gz"
            expected = packing.write_bundle(path, files)
            self.assertEqual(packing.verify_bundle(path, expected), 2)
            another = root / "other.tar.gz"
            os.utime(included, (1700000000, 1700000000))
            ignored.write_bytes(b"still unlisted")
            packing.write_bundle(another, files)
            self.assertEqual(path.read_bytes(), another.read_bytes())
            with self.assertRaisesRegex(ValueError, "Changed"):
                packing.verify_bundle(path, {**expected, "src/p.py": "0" * 64})
            # A new file under a selected directory must not implicitly
            # join the reviewed GPU input list.
            (root / "src").mkdir()
            included.rename(root / "src/p.py")
            ignored.rename(root / "src/another.py")
            names = [
                "src/p.py",
                "outputs/evidence/cards.json",
                "outputs/evidence/housing/cards.json",
            ]
            for name in names[1:]:
                (root / name).parent.mkdir(parents=True, exist_ok=True)
                (root / name).write_text("[]")
            with (
                patch.object(packing, "inventory", return_value=list(map(Path, names))),
                patch.object(packing, "INCLUDE_PATHS", ["src", "outputs/evidence"]),
                patch.object(packing, "local_file", side_effect=lambda p: root / p),
            ):
                self.assertEqual(set(packing.approved()), set(names))
                source = {"path": "src/another.py", "sha256": "0" * 64}
                (root / names[1]).write_text(
                    json.dumps([dict(id="other", sources=[source])])
                )
                with self.assertRaisesRegex(ValueError, "Missing approved evidence"):
                    packing.approved()
                source["path"] = "src/p.py"
                (root / names[1]).write_text(
                    json.dumps([dict(id="other", sources=[source])])
                )
                with self.assertRaisesRegex(ValueError, "Stale current card"):
                    packing.approved()
