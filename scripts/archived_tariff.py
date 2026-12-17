"""Replay the archived 2026-12-13 citywide optimizer with its hash-checked source.

This process runs the original differentiable surrogate and clearing routine only
for reproducing their historical tables. The verifier independently settles
the postings with the current exact household solvers. Revised runs use
python -m src.citywide_bilevel with a new output directory.
"""

import hashlib
import importlib.util
from pathlib import Path
import sys
import tempfile
from zipfile import ZipFile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
DIGEST = "4e313e5943b176a87b5551100297e0f901e7cbb3dd3d335f26813dc9f2a0f3d6"


def main():
    import src

    if len(sys.argv) < 2 or sys.argv[1] not in ("citywide", "groups"):
        raise ValueError("Choose citywide or groups with the original command options")
    command = sys.argv.pop(1)
    with ZipFile(ROOT / "outputs/gcp_review/executed-source.zip") as z:
        code = z.read("src/citywide_bilevel.py")
    if hashlib.sha256(code).hexdigest() != DIGEST:
        raise ValueError("The original citywide optimizer is unavailable")
    with tempfile.TemporaryDirectory() as scratch:
        path = Path(scratch) / "citywide_bilevel.py"
        path.write_bytes(code)
        # Use the archived module's own globals for order fits, optimization
        # and reissue. The shared host verifier also audits its saved orders.
        spec = importlib.util.spec_from_file_location(
            "src._archived_citywide_bilevel", path
        )
        module = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = module
        spec.loader.exec_module(module)
        if command == "citywide":
            from src import citywide_bilevel

            citywide_bilevel.main(optimizer=module)
        else:
            # Group runs import their historical policy through the usual name.
            src.citywide_bilevel = sys.modules["src.citywide_bilevel"] = module
            from src import tariff_economics

            tariff_economics.main()


if __name__ == "__main__":
    main()
