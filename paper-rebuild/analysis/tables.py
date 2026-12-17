"""Check all six TeX tables against source records and regenerated estimates."""

if not __debug__:
    raise RuntimeError("This command needs assertion checks. Disable Python optimization.")

from pathlib import Path
import pandas as pd

HOME = Path(__file__).resolve().parent
OUT = HOME / "results"
BODY = HOME.parent / "manuscript" / "body"


def data(file):
    return pd.read_csv(OUT / (file + ".csv"))


def fields(tab):
    for source in BODY.glob("*.tex"):
        s = source.read_text()
        key = r"\label{tab:" + tab + "}"
        if key in s:
            return [
                [
                    cell.replace("$", "").replace(",", "").strip()
                    for cell in line.split(r"\\")[0].split("&")
                ]
                for line in s.split(key, 1)[1]
                .split(r"\end{tabular}", 1)[0]
                .splitlines()
                if "&" in line
            ]
    raise KeyError(tab)


def check(line, values):
    assert len(line) == len(values), (line, values)
    for cell, value in zip(line, values):
        digits = len(cell.split(".")[1]) if "." in cell else 0
        assert float(f"{value:.{digits}f}") == float(cell), (cell, value)


def run():
    cov = pd.read_csv(HOME.parents[1] / "outputs/mfred_hierarchy/coverage.csv")
    for line, r in zip(fields("data")[-4:], cov.itertuples(), strict=True):
        matched = r.refit_hours if r.year != 2021 else r.validation_hours + 21
        if r.year == 2022:
            matched = r.test_hours
        check(line[:4], [r.year, r.physical_hours, r.valid_register_hours, matched])
    estimates = data("controls").set_index(["rule", "year", "contrast"])
    levels = data("levels").set_index("method")
    for line, method in zip(
        fields("levels")[-3:], ["separate", "pooled", "direct"], strict=True
    ):
        r = levels.loc[method]
        values = []
        for k in ("err", "one", "two"):
            h, w = r[k + "_h"], r[k + "_w"]
            values.extend([h, w, h - w])
        check(line[1:], values)
    changes = ["pooling", "refitting", "change"]
    lines = fields("effects")[-9:]
    for j, key in enumerate(["gain", "value", "dual"]):
        for i, label in enumerate(changes):
            r = estimates.loc["selected", 2022, label]
            line = lines[j * 3 + i]
            check(line[1:2], [r[key]])
            if line[2] == "exact":
                assert abs(r[key]) < 1e-12
            else:
                limits = line[2].strip("[]").split("\\")
                check(limits, [r[key + "_lo"], r[key + "_hi"]])
    design = [
        ("selected", 2022),
        ("selected_trim", 2022),
        ("trees", 2022),
        ("trees_trim", 2022),
        ("fixed", 2020),
        ("fixed", 2021),
        ("fixed", 2022),
        ("matched", 2022),
        ("recent", 2022),
    ]
    for line, (rule, yr) in zip(fields("sens")[-len(design) :], design, strict=True):
        a, b, c = [estimates.loc[rule, yr, i] for i in changes]
        check(
            line[1:], [a.hours, a.gain, b.gain, c.gain, c.value, a.dual, b.dual, c.dual]
        )
    crossed = data("crossed").set_index("policy").rename(columns={"peak": "daily_peak"})
    retail = data("retail").set_index(["arm", "policy"])
    treatments = [
        ("no_weather", "flat"),
        ("weather", "flat"),
        "HH",
        "HW",
        "WH",
        "WW",
        ("weather", "no_peak"),
        ("weather", "tou"),
        ("weather", "wholesale"),
        "tou_screen",
        "wholesale_screen",
    ]
    for line, key in zip(fields("retail")[-len(treatments) :], treatments, strict=True):
        r = crossed.loc[key] if isinstance(key, str) else retail.loc[key]
        check(line[2:], [r.cost, r.daily_peak, r.margin])
    times = data("timings").set_index(["study", "engine", "query"]).seconds
    for line, engine in zip(
        fields("system")[-4:],
        ["pandas_arrow", "spark2", "spark4", "spark8"],
        strict=True,
    ):
        check(
            line[1:],
            [times.loc["primary100", engine, "all_months"]]
            + [
                times.loc["citywide12854", engine, q]
                for q in ["all_months", "july_timestamp", "july_partition"]
            ],
        )
    print("Tables I–VI match the data at printed precision.")


if __name__ == "__main__":
    run()
