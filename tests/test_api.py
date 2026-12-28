"""Start the server first, then run:  python tests/test_api.py"""
import json
import statistics
import time
from pathlib import Path

import requests

URL = "http://127.0.0.1:8000"
good = json.loads((Path(__file__).parent / "sample.json").read_text())

r = requests.get(f"{URL}/health", timeout=5)
print("health     ", r.status_code, r.json())

r = requests.post(f"{URL}/predict", json=good, timeout=5)
print("good input ", r.status_code, r.json())
assert r.status_code == 200

bad_inputs = {
    "missing V3": {k: v for k, v in good.items() if k != "V3"},
    "text in Amount": {**good, "Amount": "abc"},
    "negative Amount": {**good, "Amount": -5},
    "extra field": {**good, "V11": 1.0},
}
for name, body in bad_inputs.items():
    r = requests.post(f"{URL}/predict", json=body, timeout=5)
    error = r.json()["detail"][0]
    print(f"{name:16s}", r.status_code, error["loc"], error["msg"])
    assert r.status_code == 422

r = requests.post(f"{URL}/predict_batch", json=[good, good], timeout=5)
print("batch (2)  ", r.status_code, len(r.json()), "results")
assert r.status_code == 200 and len(r.json()) == 2

for name, body in [("batch empty", []), ("batch 101", [good] * 101)]:
    r = requests.post(f"{URL}/predict_batch", json=body, timeout=5)
    error = r.json()["detail"][0]
    print(f"{name:16s}", r.status_code, error["loc"], error["msg"])
    assert r.status_code == 422

session = requests.Session()
times = []
for _ in range(100):
    start = time.perf_counter()
    session.post(f"{URL}/predict", json=good, timeout=5).raise_for_status()
    times.append((time.perf_counter() - start) * 1000)
times.sort()
print(f"100 requests: median {statistics.median(times):.1f} ms, p95 {times[94]:.1f} ms")
print("ALL CHECKS PASSED")
