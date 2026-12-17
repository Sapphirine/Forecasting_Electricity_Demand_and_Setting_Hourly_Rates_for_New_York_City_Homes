"""Compare the independent CPU replays with the published A100 results."""

import json
from pathlib import Path

import pandas as pd

OUT = Path("outputs/gcp_review")
WORK = Path("build/gcp_review")


def compare_file(relative, output=None, atol=1e-6):
    expected = pd.read_csv(OUT / (output or relative))
    actual = pd.read_csv(WORK / relative)
    pd.testing.assert_frame_equal(
        actual, expected, check_dtype=False, rtol=1e-10, atol=atol
    )


if __name__ == "__main__":
    reference = json.loads((OUT / "extras/verification.json").read_text())
    for name in reference["tables"]:
        compare_file(f"extras/{name}.csv")
    compare_file("extras/demo_settlement.csv", "checks/demo_settlement.csv")
    compare_file("sensitivity/zone_dfl_sensitivity.csv", atol=0.01)
    expected = json.loads((OUT / "checks/anchor_checks.json").read_text())
    actual = json.loads((WORK / "anchor_checks.json").read_text())
    pd.testing.assert_frame_equal(
        pd.DataFrame(actual), pd.DataFrame(expected), atol=1e-6, rtol=1e-10
    )
    print(
        "Reproduced the 11 supplemental tables, corrected dashboard settlements, price sensitivity and six posting checks."
    )
