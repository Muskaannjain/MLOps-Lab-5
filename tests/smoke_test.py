"""Checks the live serving container over the network, the way a real client would.

Run by the api-tests service in docker-compose.yml after the serving container
is healthy. Uses only the Python standard library.

Run locally against a running app with:  python tests/smoke_test.py
"""

import json
import os
import sys
import time
import urllib.error
import urllib.request

BASE = os.environ.get("API_URL", "http://127.0.0.1:8080").rstrip("/")


def _decode(raw: bytes):
    """JSON responses become Python objects; anything else (the HTML page) stays text."""
    try:
        return json.loads(raw)
    except ValueError:
        return raw.decode(errors="replace")


def _parse(raw):
    try:
        return json.loads(raw)
    except ValueError:
        return raw.decode(errors="replace")  # the dashboard page is HTML, not JSON


def call(method, path, body=None, content_type="application/json"):
    data = body.encode() if isinstance(body, str) else body
    req = urllib.request.Request(BASE + path, data=data, method=method)
    if data is not None:
        req.add_header("Content-Type", content_type)
    try:
        with urllib.request.urlopen(req, timeout=10) as res:
            return res.status, _decode(res.read())
    except urllib.error.HTTPError as err:
        return err.code, _decode(err.read())


def wait_until_up(seconds=60):
    deadline = time.time() + seconds
    while time.time() < deadline:
        try:
            if call("GET", "/health")[0] == 200:
                return True
        except OSError:
            pass
        time.sleep(1)
    return False


def main() -> int:
    print(f"Smoke test against {BASE}")
    if not wait_until_up():
        print("FAIL  the app did not answer /health within 60 seconds")
        return 1

    status, sample = call("GET", "/api/sample")
    good = sample["features"] if status == 200 else {}

    def with_change(field, value):
        payload = dict(good)
        payload[field] = value
        return json.dumps(payload)

    without_hue = {k: v for k, v in good.items() if k != "hue"}
    checks = [
        ("health check", "GET", "/health", None, None, 200),
        ("dashboard page", "GET", "/", None, None, 200),
        ("model info", "GET", "/api/model-info", None, None, 200),
        ("valid prediction", "POST", "/api/predict", json.dumps(good), None, 200),
        ("missing field", "POST", "/api/predict", json.dumps(without_hue), None, 400),
        ("text instead of number", "POST", "/api/predict", with_change("hue", "abc"), None, 400),
        ("negative value", "POST", "/api/predict", with_change("ash", -1), None, 400),
        ("unrealistic value", "POST", "/api/predict", with_change("proline", 99999), None, 400),
        ("NaN value", "POST", "/api/predict",
         json.dumps(good).replace(json.dumps(good["alcohol"]), "NaN", 1), None, 400),
        ("unknown field", "POST", "/api/predict", with_change("price", 10), None, 400),
        ("broken JSON", "POST", "/api/predict", "{oops", None, 400),
        ("wrong content type", "POST", "/api/predict", "alcohol=13", "text/plain", 415),
        ("GET on predict", "GET", "/api/predict", None, None, 405),
        ("unknown route", "GET", "/api/nothing", None, None, 404),
        ("body too large", "POST", "/api/predict", json.dumps({"x": "a" * 20000}), None, 413),
    ]

    failures = 0
    for name, method, path, body, ctype, expected in checks:
        got, response = call(method, path, body, ctype or "application/json")
        ok = got == expected
        failures += not ok
        print(f"{'PASS' if ok else 'FAIL'}  {name:<24} expected {expected}, got {got}")
        if name == "valid prediction" and ok:
            print(f"      predicted {response['predicted_class']} "
                  f"({response['confidence']:.0%}), true class {sample['true_class']}")

    print(f"\n{len(checks) - failures} of {len(checks)} checks passed")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
