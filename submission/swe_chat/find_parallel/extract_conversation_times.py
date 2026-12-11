#!/usr/bin/env python3
import sys

import pyarrow.parquet as pq


def main():
    src, dst = sys.argv[1], sys.argv[2]
    table = pq.read_table(src, columns=["session_id", "timestamp", "turn_type"])
    pq.write_table(table, dst)
    print(f"{dst}: {table.num_rows:,} rows")


if __name__ == "__main__":
    main()
