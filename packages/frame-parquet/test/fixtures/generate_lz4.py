#!/usr/bin/env python3
"""
Generate lz4_polars.parquet and lz4_duckdb.parquet, for test/lz4.test.ts. Needs polars, duckdb and pyarrow.

pyarrow writes LZ4_RAW too, but here the files come from other writers. Row n holds n, a text of repeats and one letter
12 times. The lengths of the repeats include those around the limits of LZ4: 4 (the shortest match), 4 + 15 and
4 + 15 + 255 (one more length byte each).
test/lz4.test.ts builds the same rows.
"""
import os

import duckdb
import polars as pl

HERE = os.path.dirname(os.path.abspath(__file__))
ROWS = 400

rows = pl.DataFrame({
    "n": range(ROWS),
    "s": [f"{n * 7919 % 10007}:" + "ab" * (n % 5) + "x" * n for n in range(ROWS)],
    "letters": [chr(97 + n % 26) * 12 for n in range(ROWS)],
})
rows.write_parquet(os.path.join(HERE, "lz4_polars.parquet"), compression="lz4", statistics=False)
lz4_rows = rows.to_arrow()
target = os.path.join(HERE, "lz4_duckdb.parquet")
duckdb.sql(f"COPY (SELECT n, s::VARCHAR AS s, letters::VARCHAR AS letters FROM lz4_rows) TO '{target}' (FORMAT parquet, COMPRESSION lz4_raw)")
