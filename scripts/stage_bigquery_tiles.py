"""Build the BigQuery-compatible Hive tile layout by copying objects within GCS."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from urllib.parse import quote

import pyarrow.parquet as pq

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.gcp_project import BUCKET, gcloud, session, verify_project
from src.gpu_system_engines import REAL
from src.gcp_cloud_benchmark import TILED


def stage(annual):
    verify_project()
    copies, remainder = divmod(TILED, REAL)
    with TemporaryDirectory() as temporary:
        temporary = Path(temporary)
        warehouse = temporary / "annual"
        partials = temporary / "partials"
        for month in range(1, 13):
            path = annual / f"month={month:02d}" / "part.parquet"
            parquet = pq.ParquetFile(path)
            n, spare = divmod(parquet.metadata.num_rows, REAL)
            if spare:
                raise ValueError(f"Invalid monthly ledger: {path}")
            left = remainder * n
            dest = partials / f"month=2018-{month:02d}-01" / f"tile={copies}" / "part.parquet"
            full = warehouse / path.parent.name / path.name
            full.parent.mkdir(parents=True, exist_ok=True)
            dest.parent.mkdir(parents=True, exist_ok=True)
            options = dict(compression="zstd", coerce_timestamps="us")
            with (pq.ParquetWriter(full, parquet.schema_arrow, **options) as base,
                  pq.ParquetWriter(dest, parquet.schema_arrow, **options) as prefix):
                for row_group in range(parquet.num_row_groups):
                    table = parquet.read_row_group(row_group)
                    base.write_table(table)
                    if left:
                        part = table.slice(0, left)
                        prefix.write_table(part)
                        left -= len(part)
                if left:
                    raise ValueError(f"Partial tile missing rows: {path}")
        gcloud("storage", "rsync", "--recursive", str(warehouse), f"gs://{BUCKET}/inputs/annual_warehouse")
        gcloud("storage", "rsync", "--recursive", str(partials), f"gs://{BUCKET}/inputs/bq_tiled")
    with session() as client:
        root = f"https://storage.googleapis.com/storage/v1/b/{BUCKET}/o/"
        def copy(task):
            month, dest = task
            name = f"inputs/annual_warehouse/month={month:02d}/part.parquet"
            r = client.post(
                root + quote(name, safe="") + f"/copyTo/b/{BUCKET}/o/" + quote(dest, safe=""),
                timeout=30,
            )
            r.raise_for_status()

        tasks = []
        for month in range(1, 13):
            rel = f"month=2018-{month:02d}-01"
            tasks.append((month, f"inputs/bq_real/{rel}/tile=0/part.parquet"))
            tasks.extend((month, f"inputs/bq_tiled/{rel}/tile={tile}/part.parquet") for tile in range(copies))
        with ThreadPoolExecutor(max_workers=12) as pool:
            list(pool.map(copy, tasks))
        print(f"Staged {len(tasks)} BigQuery Hive copies and 12 partial objects.", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("annual_warehouse", type=Path, help="The original twelve monthly UTC Parquet inputs")
    stage(parser.parse_args().annual_warehouse)
