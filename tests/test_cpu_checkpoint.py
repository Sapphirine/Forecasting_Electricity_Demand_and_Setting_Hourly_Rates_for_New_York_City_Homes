"""Resume a short scratch fixture and reject any partially restored run."""
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from scripts import cpu_checkpoint as save


class CheckpointTests(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.folder = Path(temp.name)
        self.original = self.folder / "source"
        self.target = self.folder / "scratch"
        self.target.mkdir()
        for part in ("src", "scripts", "requirements", "outputs"):
            parent = self.original / part
            parent.mkdir(parents=True)
            (parent / "fixture.txt").write_bytes(part.encode())
        self.steps = [["first", "comparison"], save.BOUNDARIES["profiles"].split()]
        env = patch.object(save, "environment", return_value={"python": "fixture"})
        env.start()
        self.addCleanup(env.stop)
        self.point = save.checkpoint(
            self.folder, self.original, "profiles", {"first comparison": 0.5}
        )

    def resume(self):
        return save.restore(self.point, self.target, self.original, self.steps)

    def test_fresh_copy_and_boundaries(self):
        from scripts.replay_cpu import STEPS
        for step in save.BOUNDARIES.values():
            self.assertEqual([" ".join(cmd) for cmd in STEPS].count(step), 1)
        index, seconds = self.resume()
        self.assertEqual(index, 1)
        self.assertEqual(seconds, {"first comparison": 0.5})
        self.assertEqual(save.fingerprint(self.target), save.fingerprint(self.original))
        with self.assertRaisesRegex(ValueError, "empty scratch"):
            self.resume()

    def test_checksum_and_environment(self):
        with patch.object(save, "environment", return_value={"python": "mismatch"}):
            with self.assertRaisesRegex(ValueError, "environment changed"):
                self.resume()
        (self.point / "checkout/outputs/fixture.txt").write_bytes(b"drift")
        with self.assertRaisesRegex(ValueError, "checksum"):
            self.resume()
        self.assertFalse(any(self.target.iterdir()))

    def test_program_and_order_change(self):
        self.steps.insert(0, ["unexpected"])
        with self.assertRaisesRegex(ValueError, "steps"):
            self.resume()
        self.steps.pop(0)
        (self.original / "scripts/fixture.txt").write_bytes(b"stale")
        with self.assertRaisesRegex(ValueError, "scripts"):
            self.resume()


if __name__ == "__main__":
    unittest.main()
