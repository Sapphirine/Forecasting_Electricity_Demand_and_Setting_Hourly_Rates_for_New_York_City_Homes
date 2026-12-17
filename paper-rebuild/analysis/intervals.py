"""Bind printed uncertainty intervals to experiments, metrics, and comparison arms."""

from functools import lru_cache
import argparse
from pathlib import Path
import re

import pandas as pd

ROOT = Path(__file__).resolve().parent
PAIR = re.compile(r"\[(-?\d+\.\d+),(\\,|\s*)(-?\d+\.\d+)\]")


@lru_cache(None)
def data(file):
    return pd.read_csv(ROOT / "results" / (file + ".csv"))


def interval(file, measure, digits=3, **fields):
    table = data(file)
    for key, value in fields.items():
        table = table.loc[table[key].eq(value)]
    if len(table) != 1:
        raise ValueError(f"{file} {fields} selects {len(table)} rows")
    return tuple(
        f"{table.iloc[0][measure + suffix]:.{digits}f}" for suffix in ("_lo", "_hi")
    )


def bindings():
    def control(arm, k, rule="selected"):
        return interval("controls", k, year=2022, rule=rule, contrast=arm)

    def block(arm):
        return interval(
            "model_comparison",
            "dual",
            model="selected",
            trimmed=False,
            block=28,
            contrast=arm,
        )

    def trees(trim):
        return interval(
            "model_comparison",
            "dual",
            model="trees_minus_ridge",
            trimmed=trim,
            block=7,
            contrast="refitting",
        )

    def los(k):
        return interval(
            "losalamos",
            k,
            digits=2,
            year=2018,
            size=119,
            clock="mountain",
            history="history",
        )

    changes = ["pooling", "refitting", "change"]
    return {
        "abstract": [
            control("change", "value"),
            control("change", "dual"),
            control("pooling", "dual", "seasonal_recent"),
        ],
        "results": [
            *(control(k, "gain") for k in changes),
            *(control(k, "value") for k in changes[1:]),
            *(control(k, "dual") for k in changes),
            control("direct", "value"),
            interval("timing", "timing"),
            control("refitting", "dual", "selected_trim"),
            interval("fees", "change", fee=1),
            interval("fees", "change", fee=10),
            interval("controls", "value", year=2020, rule="fixed", contrast="change"),
            control("direct", "value", "recent"),
            control("pooling", "gain", "seasonal"),
            control("pooling", "gain", "seasonal_recent"),
            control("pooling", "dual", "seasonal_recent"),
            control("change", "dual", "trees"),
            trees(False),
            trees(True),
            interval("coverage", "gain", case="full", method="change"),
            interval("coverage", "signed", case="full", method="change"),
            interval("contrasts", "scale", year=2022, rule="selected", block=28),
            *(block(k) for k in changes),
            interval("calendar", "gain", method="by_month"),
            interval("calendar", "change", method="by_month"),
            los("single"),
            los("change"),
        ],
        "retail": [interval("retail_contrasts", "day", outcome="optimized")],
    }


def check(refresh=False):
    total = 0
    for stem, rows in bindings().items():
        path = ROOT.parent / "manuscript/body" / (stem + ".tex")
        text = path.read_text(encoding="utf-8")
        if len(PAIR.findall(text)) != len(rows):
            raise ValueError(f"Update interval bindings in {path.name}")
        updates = iter(rows)

        def replace(match):
            left, right = next(updates)
            return "[" + left + "," + match[2] + right + "]"

        rendered = PAIR.sub(replace, text)
        if refresh:
            path.write_text(rendered, encoding="utf-8")
        elif rendered != text:
            raise ValueError(f"Interval mismatch in {path.name}")
        total += len(rows)
    print(
        "Updated" if refresh else "Matched",
        total,
        "printed uncertainty intervals to their source rows.",
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--refresh",
        action="store_true",
        help="Write the checked bounds to the TeX source.",
    )
    check(parser.parse_args().refresh)
