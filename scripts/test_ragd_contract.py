#!/usr/bin/env python3
"""RAG <-> Server contract acceptance test for boji_ragd.

Usage:
  python3 scripts/test_ragd_contract.py \
    --artifact ./out/index-v1 \
    --ragd ./out/build/linux-debug/boji_ragd \
    --query "向量检索"

Validates: framing, envelope, health fields, search params/response fields,
include_text=false, unknown-op error. Linux/Unix only (UDS).

中文说明：
  启动一个临时 boji_ragd（独立 UDS socket），按 Server 的真实调用方式
  逐项检查协议契约：
    * health：kb_version/dim/index_type/fts_ver/num_chunks
    * search：top_k/candidates/filters/include_text，text 完整 + snippet ≤240
    * search.kb_version 与 health 一致
    * filters：空对象=不过滤；缺失 key=空结果；非标量=BAD_REQUEST
    * include_text=false 不返回 text
    * embed_batch：base64 float32 长度
    * reload：错误目录/版本不匹配
  它不评估检索质量，只保证 Server 能按契约解析响应。
  依赖 Linux/Unix 的 AF_UNIX；Windows 本机不能直接跑。
"""

import argparse
import base64
import json
import os
import socket
import struct
import subprocess
import sys
import time


def read_exact(sock: socket.socket, n: int) -> bytes:
    buf = b""
    while len(buf) < n:
        chunk = sock.recv(n - len(buf))
        if not chunk:
            raise ConnectionError("connection closed")
        buf += chunk
    return buf


def call(sock_path: str, req: dict, timeout: float = 10.0) -> dict:
    s = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    s.settimeout(timeout)
    try:
        s.connect(sock_path)
        payload = json.dumps(req, ensure_ascii=False).encode("utf-8")
        s.sendall(struct.pack(">I", len(payload)) + payload)
        n = struct.unpack(">I", read_exact(s, 4))[0]
        body = read_exact(s, n)
        return json.loads(body.decode("utf-8"))
    finally:
        s.close()


def check(cond: bool, msg: str, failures: list[str]) -> None:
    if cond:
        print(f"PASS  {msg}")
    else:
        print(f"FAIL  {msg}")
        failures.append(msg)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--artifact", required=True)
    ap.add_argument("--ragd", default="./out/build/linux-debug/boji_ragd")
    ap.add_argument("--query", default="向量检索")
    ap.add_argument("--embed-model", default="")
    ap.add_argument("--tokenizer", default="")
    ap.add_argument("--config", default="", help="传给 boji_ragd 的 JSON 配置文件")
    ap.add_argument("--workers", type=int, default=0, help="0 表示用 boji_ragd 默认值")
    ap.add_argument("--max-connections", type=int, default=0)
    ap.add_argument("--queue", type=int, default=0)
    ap.add_argument("--intra-op", type=int, default=-1, help="-1 表示不覆盖")
    args = ap.parse_args()

    sock_path = f"/tmp/bojirag_contract_{os.getpid()}.sock"
    cmd = [args.ragd, "--artifact", args.artifact, "--endpoint", f"uds://{sock_path}"]
    if args.config:
        cmd += ["--config", args.config]
    if args.embed_model:
        cmd += ["--embed-model", args.embed_model]
    if args.tokenizer:
        cmd += ["--tokenizer", args.tokenizer]
    if args.workers > 0:
        cmd += ["--workers", str(args.workers)]
    if args.max_connections > 0:
        cmd += ["--max-connections", str(args.max_connections)]
    if args.queue > 0:
        cmd += ["--queue", str(args.queue)]
    if args.intra_op >= 0:
        cmd += ["--intra-op", str(args.intra_op)]

    proc = subprocess.Popen(cmd)
    failures: list[str] = []
    try:
        for _ in range(300):
            if os.path.exists(sock_path):
                break
            if proc.poll() is not None:
                print("FAIL  boji_ragd exited before listening")
                return 1
            time.sleep(0.1)
        else:
            print("FAIL  socket not ready")
            return 1

        # health
        health = call(sock_path, {"v": 1, "id": 1, "op": "health"})
        check(health.get("ok") is True, "health ok", failures)
        hr = health.get("result", {})
        check(isinstance(hr.get("kb_version"), str) and len(hr["kb_version"]) == 64,
              "health.kb_version is 64-hex", failures)
        check(isinstance(hr.get("num_chunks"), int) and hr["num_chunks"] > 0,
              "health.num_chunks > 0", failures)
        check(isinstance(hr.get("embedder"), str) and bool(hr["embedder"]),
              "health.embedder", failures)
        check(isinstance(hr.get("dim"), int) and hr["dim"] > 0,
              "health.dim > 0", failures)
        check(isinstance(hr.get("index_type"), str) and bool(hr["index_type"]),
              "health.index_type", failures)
        check(isinstance(hr.get("fts_ver"), str) and bool(hr["fts_ver"]),
              "health.fts_ver", failures)
        for key in ("workers", "max_connections", "inflight", "reloading",
                    "queue_depth", "queue_bytes", "max_frame_bytes",
                    "request_timeout_ms"):
            check(key in hr, f"health.{key} present", failures)

        # search with the exact Server contract parameters
        params = {
            "query": args.query,
            "top_k": 3,
            "candidates": 20,
            "use_bm25": True,
            "rerank": False,
            "include_text": True,
            "deduplicate": True,
        }
        t0 = time.monotonic()
        resp = call(sock_path, {"v": 1, "id": 2, "op": "search", "params": params})
        elapsed = time.monotonic() - t0
        check(resp.get("ok") is True, "search ok", failures)
        check(resp.get("result", {}).get("kb_version") == hr.get("kb_version"),
              "search.kb_version matches health", failures)
        check(elapsed < 5.0, f"search latency < 5s (got {elapsed:.3f}s)", failures)
        hits = resp.get("result", {}).get("hits", [])
        check(isinstance(hits, list) and len(hits) > 0, "search hits non-empty", failures)
        check(resp.get("result", {}).get("zero_hit") is False,
              "non-empty search zero_hit=false", failures)
        if hits:
            chunk_ids = [x.get("chunk_id") for x in hits]
            check(len(chunk_ids) == len(set(chunk_ids)),
                  "hit.chunk_id unique within response", failures)
            h = hits[0]
            for key in ("chunk_id", "doc_id", "book", "source_path", "metadata", "page",
                        "page_end", "section", "score", "vector_score", "bm25_score",
                        "is_exercise", "is_answer", "is_example", "snippet", "text"):
                check(key in h, f"hit.{key} present", failures)
            check(isinstance(h.get("chunk_id"), str) and h["chunk_id"].startswith("c-"),
                  "hit.chunk_id is c-<id> string", failures)
            check(isinstance(h.get("doc_id"), int) or
                  (isinstance(h.get("doc_id"), str) and h["doc_id"].isdigit()),
                  "hit.doc_id int or numeric string", failures)
            for key in ("page", "page_end"):
                check(h.get(key) is None or isinstance(h.get(key), int),
                      f"hit.{key} int or null", failures)
            for key in ("score", "vector_score", "bm25_score"):
                check(isinstance(h.get(key), (int, float)),
                      f"hit.{key} numeric", failures)
            for key in ("book", "section", "snippet"):
                check(isinstance(h.get(key), str), f"hit.{key} string", failures)
            for key in ("book", "source_path", "section"):
                val = h.get(key, "")
                check(isinstance(val, str) and "\n" not in val and "\r" not in val,
                      f"hit.{key} single-line", failures)
                check(isinstance(val, str) and not val.lstrip().startswith("["),
                      f"hit.{key} no line-start [ marker", failures)
            for key in ("is_exercise", "is_answer", "is_example"):
                check(isinstance(h.get(key), bool), f"hit.{key} bool", failures)
            check(isinstance(h.get("metadata"), dict), "hit.metadata is object", failures)
            for key, val in h.get("metadata", {}).items():
                check(isinstance(val, str) and "\n" not in val and "\r" not in val,
                      f"metadata[{key}] single-line", failures)
                check(not val.lstrip().startswith("[") if isinstance(val, str) else False,
                      f"metadata[{key}] no line-start [ marker", failures)
            check(isinstance(h.get("text"), str) and len(h["text"]) > 0,
                  "hit.text non-empty", failures)
            check(isinstance(h.get("snippet"), str) and len(h["snippet"]) <= 240,
                  "hit.snippet <= 240 chars", failures)
            if isinstance(h.get("snippet"), str) and isinstance(h.get("text"), str):
                core = h["snippet"].strip("…")
                check(core in h["text"], "snippet is substring of text", failures)

        # 输入上限：超长 query / embed_batch 单条文本必须 BAD_REQUEST
        long_q = dict(params)
        long_q["query"] = "x" * 5000
        rq = call(sock_path, {"v": 1, "id": 20, "op": "search", "params": long_q})
        check(rq.get("ok") is False and rq.get("code") == "BAD_REQUEST",
              "oversized query -> BAD_REQUEST", failures)

        long_eb = call(sock_path, {"v": 1, "id": 21, "op": "embed_batch",
                                   "params": {"texts": ["x" * 70000]}})
        check(long_eb.get("ok") is False and long_eb.get("code") == "BAD_REQUEST",
              "oversized embed_batch text -> BAD_REQUEST", failures)

        # include_text=false
        p2 = dict(params)
        p2["include_text"] = False
        resp2 = call(sock_path, {"v": 1, "id": 3, "op": "search", "params": p2})
        hits2 = resp2.get("result", {}).get("hits", [])
        check(resp2.get("ok") is True and hits2 and "text" not in hits2[0],
              "include_text=false omits text", failures)

        # 阈值：把两路阈值都拉到极高，应返回空 + threshold_filtered。
        pthr = dict(params)
        pthr["min_vector_score"] = 0.999
        pthr["min_bm25_score"] = 999999
        resp_thr = call(sock_path, {"v": 1, "id": 9, "op": "search", "params": pthr})
        rr = resp_thr.get("result", {})
        check(resp_thr.get("ok") is True and rr.get("hits") == [],
              "high thresholds -> empty hits", failures)
        check(rr.get("zero_hit") is True, "high thresholds zero_hit=true", failures)
        check(rr.get("zero_reason") == "THRESHOLD_FILTERED",
              "high thresholds zero_reason=THRESHOLD_FILTERED", failures)
        stt = rr.get("stats", {})
        check(stt.get("threshold_filtered") is True,
              "threshold_filtered flag", failures)
        for key in ("best_vector_score", "best_bm25_score", "vector_candidates",
                    "bm25_candidates", "timed_out", "bm25_error", "attributes_error"):
            check(key in stt, f"stats.{key} present", failures)

        # 通用 filters：空对象 = 不过滤；未知 key = 不匹配（不是错误）。
        p3 = dict(params)
        p3["filters"] = {}
        resp3 = call(sock_path, {"v": 1, "id": 6, "op": "search", "params": p3})
        hits3 = resp3.get("result", {}).get("hits", [])
        check(resp3.get("ok") is True and len(hits3) == len(hits),
              "empty filters behaves as no filter", failures)

        p4 = dict(params)
        p4["filters"] = {"__no_such_key__": "x"}
        resp4 = call(sock_path, {"v": 1, "id": 7, "op": "search", "params": p4})
        check(resp4.get("ok") is True and resp4.get("result", {}).get("hits") == [],
              "missing filter key -> empty hits", failures)
        check(resp4.get("result", {}).get("zero_hit") is True,
              "missing filter key zero_hit=true", failures)

        p5 = dict(params)
        p5["filters"] = {"bad": {"nested": 1}}
        resp5 = call(sock_path, {"v": 1, "id": 8, "op": "search", "params": p5})
        check(resp5.get("ok") is False and resp5.get("code") == "BAD_REQUEST",
              "non-scalar filter -> BAD_REQUEST", failures)

        # 超大帧：只发长度头，不应先把 payload 读入内存；期望 BAD_REQUEST 后关闭。
        try:
            s = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
            s.settimeout(2)
            s.connect(sock_path)
            s.sendall(struct.pack(">I", 64 * 1024 * 1024 + 1))
            head = s.recv(4)
            if len(head) == 4:
                n = struct.unpack(">I", head)[0]
                data = b""
                while len(data) < n:
                    data += s.recv(n - len(data))
                err_big = json.loads(data)
                check(err_big.get("ok") is False and err_big.get("code") == "BAD_REQUEST",
                      "oversized frame -> BAD_REQUEST", failures)
            else:
                check(False, "oversized frame response", failures)
            s.close()
        except OSError as exc:
            check(False, f"oversized frame test: {exc}", failures)

        # unknown op -> NOT_FOUND
        err = call(sock_path, {"v": 1, "id": 4, "op": "no_such_op"})
        check(err.get("ok") is False and err.get("code") == "NOT_FOUND",
              "unknown op -> NOT_FOUND", failures)

        # embed_batch: 2 条文本，返回 base64 float32
        eb = call(sock_path, {"v": 1, "id": 5, "op": "embed_batch",
                              "params": {"texts": ["第一段", "第二段"],
                                         "encoding": "base64"}})
        check(eb.get("ok") is True, "embed_batch ok", failures)
        er = eb.get("result", {})
        check(er.get("dim") == hr.get("dim"), "embed_batch dim matches health", failures)
        try:
            raw = base64.b64decode(er.get("values", ""), validate=True)
            expected = 2 * int(er.get("dim", 0)) * 4
            check(len(raw) == expected, "embed_batch float32 length", failures)
        except Exception as e:
            check(False, f"embed_batch base64 decode ({e})", failures)

        # reload 当前目录：成功且 kb_version 不变
        rparams = {"dir": args.artifact}
        if args.embed_model:
            rparams["embed_model"] = args.embed_model
        if args.tokenizer:
            rparams["tokenizer"] = args.tokenizer
        rl = call(sock_path, {"v": 1, "id": 6, "op": "reload", "params": rparams},
                  timeout=30.0)
        check(rl.get("ok") is True, "reload ok", failures)
        check(rl.get("result", {}).get("kb_version") == hr.get("kb_version"),
              "reload keeps kb_version", failures)

    finally:
        proc.terminate()
        try:
            proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            proc.kill()
        if os.path.exists(sock_path):
            os.unlink(sock_path)

    if failures:
        print(f"\n{len(failures)} contract check(s) failed")
        return 1
    print("\nRAG contract checks passed")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
