import csv
import json
import math
import platform
import statistics
import threading
import time
import tracemalloc
from http.client import HTTPConnection

from models import features, scorer
from service import server, Service


def p95(values):
    return sorted(values)[math.ceil(.95 * len(values)) - 1]


def measure(model, rows, out, fast, repeat, n=300):
    payload = [json.dumps(r.order._asdict()).encode() for r in rows[:n + 100]]
    keys = [features(r.order, r.count) for r in rows[:n + 100]]
    predict = scorer(model, fast)
    with server(model, fast=fast) as api:
        worker = threading.Thread(target=api.serve_forever, args=(.01,), daemon=True)
        worker.start()
        client = HTTPConnection(*api.server_address, timeout=3)
        try:
            for i, body in enumerate(payload):
                if i % 10 == 0:
                    deadline = time.perf_counter_ns()
                    if i >= 100:
                        deadline = start + (i - 100) // 10 * 100_000_000
                        time.sleep(max(0, deadline - time.perf_counter_ns()) / 1e9)
                t = time.perf_counter_ns()
                score = predict(keys[i])
                elapsed = time.perf_counter_ns() - t
                sent = time.perf_counter_ns()
                client.request("POST", "/predict", body)
                response = client.getresponse()
                raw = response.read()
                end = time.perf_counter_ns()
                assert response.status == 200 and json.loads(raw)["probability"] == score
                if i == 99:
                    start = time.perf_counter_ns()
                if i >= 100:
                    out.writerow([model["version"], int(fast), repeat, i - 100,
                                  elapsed, end - sent, end - deadline])
        finally:
            client.close()
            api.shutdown()
            worker.join()
    tracemalloc.start()
    app = Service(model, fast)
    for body in payload:
        app.handle(body)
    peak = tracemalloc.get_traced_memory()[1]
    tracemalloc.stop()
    return peak


def benchmark(folder, current, candidate, rows):
    fields = ["version", "cache", "repeat", "index", "model_ns", "http_ns", "burst_ns"]
    runs = {"plain": (current, False), "cache": (current, True), "refit": (candidate, True)}
    summary = {}
    with (folder / "timings.csv").open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(fields)
        for repeat in range(3):
            for name in (list(runs) if repeat % 2 == 0 else list(runs)[::-1]):
                model, fast = runs[name]
                stats = summary.setdefault(name, dict(bytes=len(json.dumps(model).encode()), peaks=[]))
                stats["peaks"].append(measure(model, rows, writer, fast, repeat))
    with (folder / "timings.csv").open() as f:
        raw = list(csv.DictReader(f))
    for name, (model, fast) in runs.items():
        subset = [r for r in raw if r["version"] == model["version"] and int(r["cache"]) == fast]
        for field in fields[4:]:
            values = [int(r[field]) / 1e6 for r in subset]
            summary[name][field[:-3]] = dict(median=statistics.median(values), p95=p95(values))
    cpu = platform.machine()
    try:
        with open("/proc/cpuinfo") as f:
            cpu = next(line.split(":")[-1].strip() for line in f if "model name" in line)
    except (OSError, StopIteration):
        pass
    summary["host"] = [platform.platform(), cpu, platform.python_version()]
    return summary
