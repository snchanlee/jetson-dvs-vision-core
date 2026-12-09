// Temporal co-observation only: no spatial calibration or causal attribution.
(() => {
  const output = document.getElementById('fusion-result');
  const detail = document.getElementById('fusion-detail');
  const recent = document.getElementById('fusion-recent');
  const samples = [];
  const history = [];
  let previous = null;
  let lastEvent = 0;
  let lastSession = null;

  const median = (items) => {
    const sorted = [...items].sort((a, b) => a - b);
    const middle = Math.floor(sorted.length / 2);
    return sorted.length % 2 ? sorted[middle] : (sorted[middle - 1] + sorted[middle]) / 2;
  };
  const getJson = async (path) => {
    const response = await fetch(path, { cache: 'no-store' });
    if (!response.ok) throw new Error('연결 안 됨');
    return response.json();
  };

  async function sample() {
    try {
      const [dvs, camera] = await Promise.all([getJson('/dvs'), getJson('/camera-status')]);
      const now = performance.now();
      const age = Date.now() / 1000 - Number(camera.frame_time);
      const dvsReady = dvs.state === 'live' && dvs.last_good_age < 3 && dvs.update_age < 3;
      const cameraReady = camera.camera_on && camera.detector_ready && age >= -5 && age < 3;
      if (!dvsReady || !cameraReady) {
        output.textContent = '분석 대기 중';
        detail.textContent = !dvsReady ? 'DVS 데이터가 멈췄거나 오래되었습니다.' : '일반 카메라 탐지 결과가 준비되지 않았습니다.';
        previous = null;
        samples.length = 0;
      } else {
        const detections = (camera.detections || []).filter((d) => d.confidence >= 0.5);
        const people = detections.filter((d) => d.class_id === 0).length;
        const objects = detections.filter((d) => d.class_id !== 0).length;
        const objectsText = `사람 ${people}명 · 기타 객체 ${objects}개`;
        if (lastSession !== dvs.session_pid) {
          previous = null;
          samples.length = 0;
          lastSession = dvs.session_pid;
        }
        if (previous && dvs.events >= previous.events && now > previous.time) {
          const rate = (dvs.events - previous.events) * 1000 / (now - previous.time);
          const baseline = samples.length >= 8 ? median(samples) : null;
          const active = baseline !== null && rate > Math.max(50000, baseline * 1.8);
          const change = baseline === null ? '기준 측정 중' : active ? '평소보다 변화 증가' : '최근 기준 수준';
          output.textContent = `${people ? '사람 감지' : '사람 미감지'} · ${change}`;
          detail.textContent = `${objectsText} · DVS ${Math.round(rate).toLocaleString()} 이벤트/초` +
            (baseline === null ? ` · 기준 ${samples.length}/8` : ` · 최근 중앙값 ${Math.round(baseline).toLocaleString()}/초`);
          if (active && people && now - lastEvent > 5000) {
            history.unshift(`${new Date().toLocaleTimeString('ko-KR')}  사람 ${people}명 감지 + DVS 변화 증가`);
            history.splice(6);
            recent.textContent = history.join('\n');
            lastEvent = now;
          }
          samples.push(rate);
          if (samples.length > 20) samples.shift();
        } else {
          output.textContent = '두 센서 기준 측정 중';
          detail.textContent = objectsText;
        }
        previous = { events: dvs.events, time: now };
      }
    } catch (_) {
      output.textContent = '분석 대기 중';
      detail.textContent = '두 센서 서비스 연결을 확인해 주세요.';
      previous = null;
      samples.length = 0;
    }
    setTimeout(sample, 1000);
  }
  sample();
})();
