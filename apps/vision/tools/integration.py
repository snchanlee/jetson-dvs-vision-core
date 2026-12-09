"""Exercise the native service's actual camera and streaming lifecycle."""

import concurrent.futures
import json
from pathlib import Path
import time
import urllib.error
import urllib.request

URL = "http://127.0.0.1:8090"


def get(path):
    with urllib.request.urlopen(URL + path, timeout=5) as r:
        return json.load(r)


def post(path, body={}):
    return urllib.request.urlopen(
        urllib.request.Request(
            URL + path, data=json.dumps(body).encode(), headers={"Content-Type": "application/json"}
        ),
        timeout=180,
    )


def complete(body):
    events = []
    with post("/api/describe", body) as response:
        for line in response:
            events.append(json.loads(line))
    if not events or events[-1]["type"] != "done":
        raise RuntimeError(str(events[-1:]))
    if not any(e["type"] == "text" for e in events):
        raise RuntimeError("No text streamed")
    return events[-1]


with post("/api/start") as r:
    r.read()
for _ in range(45):
    state = get("/api/status")
    if state["detector_error"]:
        raise RuntimeError(state["detector_error"])
    if state["detector_ready"] and state["model_ready"]:
        break
    time.sleep(1)
else:
    raise RuntimeError("Models not ready")

# Invalid ROI must release the inference lease before the next request.
try:
    post("/api/describe", {"roi": [0.5, 0.5, 0.1, 0.1]})
    raise RuntimeError("Invalid ROI accepted")
except urllib.error.HTTPError as error:
    assert error.code == 400
assert not get("/api/status")["busy"]

report = {"runs": []}
prompt = "사진에서 확실히 보이는 주요 사물과 배치를 한국어로 두 문장으로 설명해 줘. 보이지 않는 것은 추측하지 마."
with concurrent.futures.ThreadPoolExecutor(max_workers=1) as pool:
    task = pool.submit(complete, {"prompt": prompt, "max_tokens": 96})
    for _ in range(30):
        if get("/api/status")["busy"]:
            break
        time.sleep(0.02)
    try:
        post("/api/describe", {"prompt": prompt})
        raise RuntimeError("Concurrent description accepted")
    except urllib.error.HTTPError as error:
        assert error.code == 409
    report["runs"].append(task.result())

# Cancel a response while generating; the next request must recover promptly.
response = post("/api/describe", {"prompt": prompt, "max_tokens": 256})
while True:
    event = json.loads(response.readline())
    if event["type"] == "text":
        break
response.close()
for _ in range(100):
    if not get("/api/status")["busy"]:
        break
    time.sleep(0.1)
else:
    raise RuntimeError("Client cancellation left model busy")
report["cancel_recovered"] = True
report["runs"].append(complete({"prompt": prompt, "max_tokens": 96, "roi": [0.2, 0.2, 0.95, 0.95]}))

for i in range(3):
    with post("/api/stop") as r:
        r.read()
    assert not get("/api/status")["camera_on"]
    with post("/api/start") as r:
        r.read()
    for _ in range(45):
        if get("/api/status")["detector_ready"]:
            break
        time.sleep(0.1)
    else:
        raise RuntimeError("Detector failed to restart")
report["camera_restarts"] = 3
report["passed"] = True
(Path.home() / "vlm-webcam/tuning/cpp-integration.json").write_text(
    json.dumps(report, ensure_ascii=False, indent=2)
)
print("CPP_INTEGRATION_PASS", flush=True)
