#!/usr/bin/env python3
"""Validate Chinese BM25-only recall against a built artifact.

Usage:
  python3 scripts/check_bm25.py <artifact> scripts/queries_zh.txt [--boji PATH] [--k 5]

Query file format (UTF-8, one per line):
  <query>
  <query>\t<expected_chunk_id[,chunk_id...]>   # optional

Each query is run with `boji search ... --bm25-only --ids`; a query fails if
BM25 returns no hits (or if expected IDs are provided and none match).

中文说明：
  这是 RG-04 的冒烟验收：只开 BM25 通道，逐条跑 queries_zh.txt。
  目的不是评估排序质量，而是确认“索引侧分词 == 查询侧分词”且中文能召回；
  20 条全部命中只说明 bigram 管道通了，不代表 BM25 精度足够（没有标注集）。
  queries_zh.txt 每行格式：
      查询词
      查询词<TAB>期望 chunk_id[,chunk_id...]
  不给期望 id 时，只要返回非空即算通过。
"""

import argparse
import subprocess
import sys


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("artifact", help="artifact directory")
    parser.add_argument("queries", help="UTF-8 query file")
    parser.add_argument("--boji", default="./out/build/linux-debug/boji")
    parser.add_argument("--k", type=int, default=5)
    args = parser.parse_args()

    queries = []
    with open(args.queries, encoding="utf-8-sig") as f:
        for raw in f:
            line = raw.strip()
            if not line or line.startswith("#"):
                continue
            parts = line.split("\t")
            query = parts[0].strip()
            expected = parts[1].strip() if len(parts) > 1 else ""
            if query:
                queries.append((query, expected))

    if not queries:
        print("no queries", file=sys.stderr)
        return 2

    failures = 0
    for query, expected in queries:
        cmd = [args.boji, "search", args.artifact, query,
               "--bm25-only", "--ids", "--k", str(args.k)]
        r = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8")
        if r.returncode != 0:
            print(f"FAIL  {query}  (exit {r.returncode}) {r.stderr.strip()}")
            failures += 1
            continue
        ids = [int(x) for x in r.stdout.split() if x.strip().lstrip("-").isdigit()]
        if not ids:
            print(f"FAIL  {query}  (BM25 0 hits)")
            failures += 1
            continue
        if expected:
            exp = {int(x) for x in expected.split(",") if x.strip()}
            if exp and not exp.intersection(ids):
                print(f"FAIL  {query}  (expected {sorted(exp)}, got {ids})")
                failures += 1
                continue
        print(f"PASS  {query}  ids={ids}")

    print(f"{len(queries) - failures}/{len(queries)} passed")
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
