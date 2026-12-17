"""Extract the pre-2017 publication clocks from the optional NYISO ZIP cache."""

from pathlib import Path

import pandas as pd

from src.multizone_archive import file_vintages


def collect():
    folder = Path("data/raw/multiyear/nyiso")
    tables = {}
    for product, years in (
        ("palIntegrated", "456"),
        ("damlbmp", "56"),
        ("rtlbmp", "56"),
    ):
        files = sorted(folder.glob(f"201[{years}]????{product}*zip"))
        if len(files) != len(years) * 12:
            raise FileNotFoundError(
                f"Expected {len(years) * 12} original {product} ZIP archives in {folder}"
            )
        daily = {}
        for path in files:
            daily.update(file_vintages(path))
        tables[product] = pd.Series(daily)
    result = pd.DataFrame(tables).sort_index()
    result.index = pd.DatetimeIndex(result.index, name="local_day")
    assert list(result.count()) == [1096, 731, 731]
    return result


if __name__ == "__main__":
    out = Path("build/gcp_review")
    out.mkdir(exist_ok=True, parents=True)
    collect().to_parquet(out / "vintages.parquet")
