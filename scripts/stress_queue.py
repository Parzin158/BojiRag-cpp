#!/usr/bin/env python3
"""Queue backpressure stress test for boji_ragd (Linux/Unix only).

中文说明：
  验证“队列条数 + 队列字节”双限是否生效：
    * 启动 ragd，队列 16 条、总字节 2MB、单帧 8MB；
    * 16 个连接同时发送 ~512KB 的 search 请求；
    * 期望至少一个 OVERLOADED（或请求被拒绝），进程不崩溃、RSS 不失控。
  这不是性能基准，只是内存 DoS 的回归测试。

  python3 scripts/stress_queue.py --artifact ./out --ragd ./out/build/linux-debug/boji_ragd
"""
import argparse
import json
import os
import socket
import struct
import subprocess
import threading
import time


def call(sock_path, req, timeout=10.0):
    s = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    s.settimeout(timeout)
    s.connect(sock_path)
    b = json.dumps(req).encode()
    s.sendall(struct.pack(">I", len(b)) + b)
    head = s.recv(4)
    if len(head) != 4:
        s.close()
        return None
    n = struct.unpack(">I", head)[0]
    data = b""
    while len(data) < n:
        chunk = s.recv(n - len(data))
        if not chunk:
            break
        data += chunk
    s.close()
    try:
        return json.loads(data)
    except Exception:
        return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--artifact", required=True)
    ap.add_argument("--ragd", default="./out/build/linux-debug/boji_ragd")
    ap.add_argument("--connections", type=int, default=16)
    ap.add_argument("--payload-kb", type=int, default=2048)
    args = ap.parse_args()

    sock = f"/tmp/boji_queue_{os.getpid()}.sock"
    cmd = [
        args.ragd, "--artifact", args.artifact, "--endpoint", f"uds://{sock}",
        "--queue", "16", "--queue-bytes-mb", "2", "--max-frame-mb", "8",
        "--request-timeout-ms", "4500",
    ]
    proc = subprocess.Popen(cmd)
    try:
        for _ in range(200):
            if os.path.exists(sock):
                break
            if proc.poll() is not None:
                raise SystemExit("ragd exited before listening")
            time.sleep(0.05)
        else:
            raise SystemExit("socket not ready")

        padding = "x" * (args.payload_kb * 1024)
        results = []
        lock = threading.Lock()

        def worker(i):
            req = {"v": 1, "id": i, "op": "search",
                   "params": {"query": "test", "top_k": 1, "include_text": False,
                              "padding": padding}}
            try:
                r = call(sock, req)
                code = "ok" if r and r.get("ok") else (r or {}).get("code", "closed")
            except Exception:
                code = "closed"
            with lock:
                results.append(code)

        threads = [threading.Thread(target=worker, args=(i,)) for i in range(args.connections)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()

        over = sum(1 for x in results if x == "OVERLOADED")
        ok = sum(1 for x in results if x == "ok")
        print(f"results={results}")
        print(f"ok={ok} overloaded={over} closed={results.count('closed')}")
        if over == 0:
            raise SystemExit("FAIL: expected at least one OVERLOADED")
        if proc.poll() is not None:
            raise SystemExit("FAIL: ragd crashed")
        print("PASS: queue byte backpressure works")
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            proc.kill()
        if os.path.exists(sock):
            os.unlink(sock)


if __name__ == "__main__":
    main()
