// UI state and normalized ROI coordinates. Model inference lives in the C++ server.

const $ = (id) => document.getElementById(id);
let cameraOn = false,
  busy = false,
  automatic = false,
  ready = false,
  roi = null,
  drag = null,
  lastScene = -1,
  lastAuto = 0,
  lastState = null;
function cameraView(on) {
  if (cameraOn === on) return;
  cameraOn = on;
  $("stream").hidden = !on;
  $("emptyCamera").hidden = on;
  $("live").hidden = !on;
  $("dragHint").hidden = !on;
  $("cameraTag").textContent = on ? "카메라 켜짐" : "카메라 꺼짐";
  $("cameraTag").classList.toggle("off", !on);
  if (on) $("stream").src = "/stream.mjpg?t=" + Date.now();
  else {
    $("stream").removeAttribute("src");
    setRoi(null);
  }
}
async function post(path, data = {}) {
  const r = await fetch(path, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(data),
  });
  if (!r.ok) {
    const e = await r.json();
    throw Error(e.error || r.statusText);
  }
  return r;
}
async function start() {
  await post("/api/start");
  cameraView(true);
}
$("start").onclick = async () => {
  try {
    $("start").disabled = true;
    await start();
  } catch (e) {
    $("status").textContent = e.message;
  } finally {
    $("start").disabled = false;
  }
};
$("stop").onclick = async () => {
  automatic = false;
  autoLabel();
  try {
    await post("/api/stop");
    cameraView(false);
    $("objects").textContent = "카메라가 꺼져 있습니다.";
    $("count").textContent = "—";
    $("fps").textContent = "—";
  } catch (e) {
    $("status").textContent = e.message;
  }
};
function setRoi(box) {
  roi = box;
  $("selection").hidden = !box;
  $("clearRoi").hidden = !box;
  $("roiLabel").textContent = box
    ? "선택한 영역을 분석합니다"
    : "전체 화면을 분석합니다";
  if (box) {
    $("selection").style.cssText =
      `left:${box[0] * 100}%;top:${box[1] * 100}%;width:${(box[2] - box[0]) * 100}%;height:${(box[3] - box[1]) * 100}%`;
  }
}
function position(e) {
  const r = $("preview").getBoundingClientRect();
  return [
    Math.max(0, Math.min(1, (e.clientX - r.left) / r.width)),
    Math.max(0, Math.min(1, (e.clientY - r.top) / r.height)),
  ];
}
$("preview").onpointerdown = (e) => {
  if (!cameraOn) return;
  drag = position(e);
  $("preview").setPointerCapture(e.pointerId);
};
$("preview").onpointermove = (e) => {
  if (!drag) return;
  const p = position(e);
  setRoi([
    Math.min(drag[0], p[0]),
    Math.min(drag[1], p[1]),
    Math.max(drag[0], p[0]),
    Math.max(drag[1], p[1]),
  ]);
};
$("preview").onpointerup = (e) => {
  if (!drag) return;
  const p = position(e),
    box = [
      Math.min(drag[0], p[0]),
      Math.min(drag[1], p[1]),
      Math.max(drag[0], p[0]),
      Math.max(drag[1], p[1]),
    ];
  drag = null;
  setRoi(box[2] - box[0] > 0.04 && box[3] - box[1] > 0.04 ? box : null);
};
$("clearRoi").onclick = () => setRoi(null);
$("confidence").oninput = (e) =>
  ($("confidenceValue").textContent = e.target.value + "%");
$("confidence").onchange = (e) =>
  post("/api/settings", { confidence: Number(e.target.value) / 100 }).catch(
    (e) => ($("status").textContent = e.message),
  );
document
  .querySelectorAll("[data-prompt]")
  .forEach((b) => (b.onclick = () => ($("prompt").value = b.dataset.prompt)));
function autoLabel() {
  $("auto").textContent = automatic ? "자동 설명 중지" : "변화 시 자동 설명";
  $("autoHint").textContent = automatic
    ? "장면 변화를 기다립니다. 이전 설명이 끝난 뒤 새 장면을 분석합니다."
    : "자동 설명은 장면이 바뀔 때만 새로 실행합니다.";
}
$("auto").onclick = async () => {
  automatic = !automatic;
  autoLabel();
  try {
    if (automatic && !busy) {
      if (!cameraOn) await start();
      lastScene = -1;
      describe();
    }
  } catch (e) {
    automatic = false;
    autoLabel();
    $("status").textContent = e.message;
  }
};
$("describe").onclick = () => describe();
async function describe() {
  if (busy || lastState?.busy) return;
  busy = true;
  $("describe").disabled = true;
  $("answer").classList.remove("empty");
  $("answer").textContent = "";
  $("metrics").textContent = "현재 장면을 분석하고 있습니다…";
  lastAuto = Date.now();
  lastScene = lastState?.scene_version ?? -1;
  try {
    if (!cameraOn) await start();
    const r = await post("/api/describe", {
      prompt: $("prompt").value,
      max_tokens: Number($("length").value),
      roi,
    });
    const reader = r.body.getReader(),
      decoder = new TextDecoder();
    let buffer = "";
    while (true) {
      const { value, done } = await reader.read();
      buffer += decoder.decode(value || new Uint8Array(), { stream: !done });
      let pos;
      while ((pos = buffer.indexOf("\n")) >= 0) {
        const line = buffer.slice(0, pos);
        buffer = buffer.slice(pos + 1);
        if (!line) continue;
        const event = JSON.parse(line);
        if (event.type === "text") $("answer").textContent += event.text;
        if (event.type === "error") throw Error(event.error);
        if (event.type === "done") {
          $("ttft").textContent = event.first_token_seconds?.toFixed(2) ?? "—";
          $("metrics").textContent =
            `첫 응답 ${event.first_token_seconds?.toFixed(3) ?? "—"}초 · 답변 완료 ${event.seconds.toFixed(3)}초` +
            (event.timings?.predicted_per_second
              ? ` · ${event.timings.predicted_per_second.toFixed(1)} token/s`
              : "");
        }
      }
      if (done) break;
    }
  } catch (e) {
    $("answer").textContent = "설명을 완료하지 못했습니다: " + e.message;
    automatic = false;
    autoLabel();
  } finally {
    busy = false;
    $("describe").disabled = !ready;
  }
}
function render(s) {
  lastState = s;
  ready = s.model_ready;
  cameraView(s.camera_on);
  const cameraWidth = s.camera?.width ?? 640;
  const cameraHeight = s.camera?.height ?? 480;
  $("preview").style.aspectRatio = `${cameraWidth} / ${cameraHeight}`;
  const cameraName =
    { usb: "USB", v4l2: "V4L2", csi: "CSI", test: "테스트" }[
      s.camera?.backend
    ] ?? "USB";
  $("cameraTag").textContent =
    `${cameraName} 카메라 ${cameraOn ? "켜짐" : "꺼짐"}`;
  $("status").textContent = !ready
    ? "설명 모델 대기 중"
    : s.busy
      ? "장면 설명 중"
      : "설명 준비 완료";
  $("describe").disabled = !ready || busy || s.busy;
  $("auto").disabled = !ready;
  $("detectorStatus").textContent = s.detector_error
    ? "탐지 오류"
    : s.detector_ready
      ? "실시간 탐지 중"
      : "대기 중";
  const ds = s.detections || [];
  $("count").textContent = cameraOn ? ds.length : "—";
  $("fps").textContent = s.statistics?.fps ? s.statistics.fps.toFixed(1) : "—";
  const host = $("objects");
  host.replaceChildren();
  if (!ds.length) {
    const span = document.createElement("span");
    span.className = "subtle";
    span.textContent =
      s.detector_error || "현재 기준으로 탐지된 객체가 없습니다.";
    host.appendChild(span);
  }
  for (const d of ds.slice(0, 14)) {
    const b = document.createElement("button");
    b.className = "obj";
    b.textContent = d.label + " " + Math.round(d.confidence * 100) + "%";
    b.onclick = () =>
      setRoi([
        d.box[0] / cameraWidth,
        d.box[1] / cameraHeight,
        d.box[2] / cameraWidth,
        d.box[3] / cameraHeight,
      ]);
    host.appendChild(b);
  }
  const events = $("events");
  events.replaceChildren();
  for (const event of (s.events || []).slice(0, 12)) {
    const row = document.createElement("div");
    row.className = "event";
    const t = document.createElement("time");
    t.textContent = new Date(event.time * 1000).toLocaleTimeString("ko-KR", {
      hour12: false,
    });
    const txt = document.createElement("span");
    txt.textContent = event.text;
    row.append(t, txt);
    events.appendChild(row);
  }
  if (!events.childNodes.length) {
    events.textContent = "아직 기록된 변화가 없습니다.";
  }
  const p = s.statistics || {};
  $("pipeline").textContent =
    `탐지 전처리 ${p.preprocess_ms?.toFixed(2) ?? "—"}ms · 탐지 추론 ${p.inference_ms?.toFixed(2) ?? "—"}ms · 탐지 전체 ${p.native_total_ms?.toFixed(2) ?? "—"}ms · 메모리 여유 ${s.available_mib ?? "—"}MiB`;
  if (
    automatic &&
    !busy &&
    ready &&
    cameraOn &&
    s.scene_version !== lastScene &&
    Date.now() - lastAuto > 8000
  )
    describe();
}
async function poll() {
  try {
    const r = await fetch("/api/analytics");
    if (!r.ok) throw Error();
    render(await r.json());
  } catch (e) {
    $("status").textContent = "Jetson 연결을 확인해 주세요.";
  } finally {
    setTimeout(poll, 1000);
  }
}
poll();
