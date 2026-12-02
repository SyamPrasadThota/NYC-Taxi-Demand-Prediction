"""Dataset size evidence for the report (the course asks for > ~10 GB uncompressed).

Reads only Parquet footers, so it is fast even for hundreds of files.
"uncompressed_bytes" is the sum of each row group's uncompressed column-chunk size
as recorded by the file writer - i.e. how big the data is before Parquet compression.

    python -m ingest.size_report      ->  reports/dataset_size.csv and reports/dataset_size.md
"""
from __future__ import annotations

import re
from pathlib import Path

import pandas as pd
import pyarrow.parquet as pq

from common.config import CFG
from common.io import log


def file_stats(path: Path) -> dict:
    md = pq.ParquetFile(path).metadata
    uncompressed = sum(md.row_group(i).total_byte_size for i in range(md.num_row_groups))
    return {"rows": md.num_rows, "compressed_bytes": path.stat().st_size,
            "uncompressed_bytes": uncompressed}


def main() -> pd.DataFrame:
    rows = []
    for f in sorted((CFG.bronze / "tlc").glob("*/*.parquet")):
        service, _, month = f.stem.partition("_tripdata_")
        rows.append({"service": service, "month": month, "file": f.name, **file_stats(f)})
    # the CSV sources count too (they are plain text, so on-disk size = uncompressed size)
    for sub in ("events", "permits", "weather"):
        for f in sorted((CFG.bronze / sub).glob("*.csv")):
            n = sum(1 for _ in open(f, "rb")) - 1      # line count (approx. if fields contain newlines)
            year = (re.search(r"(\d{4})", f.stem) or re.search(r"(.+)", f.stem)).group(1)
            rows.append({"service": sub, "month": year, "file": f.name, "rows": n,
                         "compressed_bytes": f.stat().st_size, "uncompressed_bytes": f.stat().st_size})
    if not rows:
        raise SystemExit("no bronze files found - run `python -m ingest.download` first")
    df = pd.DataFrame(rows)
    CFG.reports_dir.mkdir(parents=True, exist_ok=True)
    df.to_csv(CFG.reports_dir / "dataset_size.csv", index=False)

    df["year"] = df["month"].str[:4]
    summary = (df.groupby(["service", "year"], as_index=False)
                 [["rows", "compressed_bytes", "uncompressed_bytes"]].sum())
    total = summary[["rows", "compressed_bytes", "uncompressed_bytes"]].sum()
    gb = 1024 ** 3
    lines = ["# Dataset size", "",
             "| source | year | rows | on disk (GB) | uncompressed (GB) |", "|---|---|---:|---:|---:|"]
    for r in summary.itertuples():
        lines.append(f"| {r.service} | {r.year} | {r.rows:,} | {r.compressed_bytes / gb:.2f} | "
                     f"{r.uncompressed_bytes / gb:.2f} |")
    lines.append(f"| **total** | | **{int(total.rows):,}** | **{total.compressed_bytes / gb:.2f}** | "
                 f"**{total.uncompressed_bytes / gb:.2f}** |")
    (CFG.reports_dir / "dataset_size.md").write_text("\n".join(lines) + "\n")
    log.info("TOTAL rows=%s on-disk=%.2f GB uncompressed=%.2f GB", f"{int(total.rows):,}",
             total.compressed_bytes / gb, total.uncompressed_bytes / gb)
    if total.uncompressed_bytes / gb < 10:
        log.warning("Below ~10 GB uncompressed. Add SERVICES=yellow,green,fhvhv to include "
                    "high-volume FHV (Uber/Lyft) trips.")
    return summary


if __name__ == "__main__":
    main()
