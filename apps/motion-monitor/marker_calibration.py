"""Experimental printed-marker calibration using local RGB and DVS streams.

This observes marker centres and event clusters while a person moves the
printed target on a single plane. It never writes a calibration itself. The
result is a proposal only, with held-out checks and no hardware time sync.
"""
import json
import struct
import sys
import threading
import time
import urllib.request
from collections import deque
from pathlib import Path

import cv2
import numpy as np

cv2.setNumThreads(1)
SNAPSHOT = Path('/dev/shm/nrv-dvs-live/snapshot.bin')
CAMERA = 'http://127.0.0.1:8093/frame-raw.jpg'
MARKER_ID = 0
PERIOD = .2
DURATION = 20
GRID_X, GRID_Y = np.meshgrid(np.arange(2, 960, 4), np.arange(2, 720, 4))
GRID_INDICES = (GRID_Y * 960 + GRID_X).astype(np.int32)


def available_mib():
    lines = Path('/proc/meminfo').read_text().splitlines()
    return int(next(x.split()[1] for x in lines if x.startswith('MemAvailable:'))) / 1024


def snapshot_grid():
    data = SNAPSHOT.read_bytes()
    if len(data) < 4:
        raise ValueError('DVS 데이터가 없습니다.')
    n = struct.unpack('!I', data[:4])[0]
    if n > 65536 or len(data) != 4 + n + 172800:
        raise ValueError('DVS 데이터가 불완전합니다.')
    meta = json.loads(data[4:4+n])
    now = time.monotonic()
    if (meta.get('state') != 'live' or not meta.get('has_frame') or
            meta.get('last_good_age', 99) >= 1 or abs(now - meta.get('monotonic', 0)) > 1):
        raise ValueError('DVS 수신이 멈췄습니다.')
    packed = np.frombuffer(data, dtype=np.uint8, offset=4+n)
    values = (packed[GRID_INDICES >> 2] >> ((GRID_INDICES & 3) * 2)) & 3
    active = np.logical_or(values == 1, values == 2)
    return meta, active.reshape(45, 4, 60, 4).sum(axis=(1, 3)).astype(np.uint8)


class DvsSamples:
    def __init__(self):
        self.frames = deque(maxlen=4)
        self.lock = threading.Lock()
        self.stop = threading.Event()
        self.error = None
        self.started = time.monotonic()

    def run(self):
        previous = None
        while not self.stop.is_set():
            try:
                meta, grid = snapshot_grid()
                if meta['snapshot_id'] != previous:
                    with self.lock:
                        self.frames.append((time.monotonic(), grid))
                    previous = meta['snapshot_id']
            except (OSError, ValueError, KeyError) as error:
                self.error = str(error)
            self.stop.wait(.05)

    def latest(self):
        with self.lock:
            current = list(self.frames)
        if len(current) < 3 or time.monotonic() - current[-1][0] > .35:
            return None
        return np.sum([grid for _, grid in current], axis=0, dtype=np.uint16)

    def stale(self, now=None, timeout=3):
        """Allow startup time and brief read errors, but reject a frozen stream."""
        with self.lock:
            last = self.frames[-1][0] if self.frames else self.started
        return (time.monotonic() if now is None else now) - last > timeout


def detect_markers(image):
    dictionary = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)
    if hasattr(cv2.aruco, 'ArucoDetector'):
        return cv2.aruco.ArucoDetector(dictionary, cv2.aruco.DetectorParameters()).detectMarkers(image)
    return cv2.aruco.detectMarkers(image, dictionary)


def camera_marker():
    with urllib.request.urlopen(CAMERA, timeout=3) as response:
        encoded = response.read(2_000_000)
    image = cv2.imdecode(np.frombuffer(encoded, dtype=np.uint8), cv2.IMREAD_GRAYSCALE)
    if image is None or image.shape != (480, 640):
        raise ValueError('카메라 영상이 준비되지 않았습니다.')
    corners, ids, _ = detect_markers(image)
    if ids is None:
        return None
    found = [c.reshape(4, 2) for c, marker_id in zip(corners, ids.ravel()) if marker_id == MARKER_ID]
    if len(found) != 1 or abs(cv2.contourArea(found[0])) < 400:
        return None
    return found[0].mean(axis=0).astype(float)


def event_centre(grid, baseline):
    # Background activity is estimated from the whole capture, per grid cell.
    # The largest compact excess is a candidate, not proof of marker identity.
    excess = grid.astype(np.int16) - baseline.astype(np.int16)
    mask = (excess >= 5).astype(np.uint8)
    mask = cv2.dilate(mask, np.ones((3, 3), np.uint8), iterations=1)
    count, labels, stats, _ = cv2.connectedComponentsWithStats(mask)
    choices = [i for i in range(1, count) if 6 <= stats[i, cv2.CC_STAT_AREA] <= 450]
    if not choices:
        return None
    i = max(choices, key=lambda j: stats[j, cv2.CC_STAT_AREA])
    ys, xs = np.nonzero((labels == i) & (excess > 0))
    if len(xs) < 3:
        return None
    weights = excess[ys, xs].astype(np.float64)
    return np.array([(np.average(xs, weights=weights)+.5)*16,
                     (np.average(ys, weights=weights)+.5)*16])


def fit_calibration(pairs):
    if len(pairs) < 25:
        raise ValueError('두 센서에서 표식의 움직임을 충분히 찾지 못했습니다.')
    source = np.asarray([p[0] for p in pairs], np.float64)
    target = np.asarray([p[1] for p in pairs], np.float64)
    if np.ptp(source[:, 0]) < 180 or np.ptp(source[:, 1]) < 120 or np.ptp(target[:, 0]) < 70 or np.ptp(target[:, 1]) < 50:
        raise ValueError('움직인 범위가 좁습니다. 같은 평면에서 넓게 움직여 주세요.')
    train_idx = np.array([i for i in range(len(pairs)) if i % 5 != 0])
    test_idx = np.array([i for i in range(len(pairs)) if i % 5 == 0])
    matrix, mask = cv2.findHomography(source[train_idx], target[train_idx], cv2.RANSAC, 18)
    if matrix is None or mask is None:
        raise ValueError('표식의 대응 관계를 계산하지 못했습니다.')
    inlier_idx = train_idx[mask.ravel().astype(bool)]
    if len(inlier_idx) < max(16, int(np.ceil(len(train_idx)*.8))):
        raise ValueError(f'표식과 DVS 움직임이 일관되게 맞지 않습니다 (일치 {len(inlier_idx)}/{len(train_idx)}).')
    hull = cv2.convexHull(source[inlier_idx].astype(np.float32)).reshape(-1, 2)
    if len(hull) < 3 or cv2.contourArea(hull) < 960*720*.025:
        raise ValueError('검증된 보정 영역이 너무 작습니다.')
    if (np.ptp(source[inlier_idx, 0]) < 180 or np.ptp(source[inlier_idx, 1]) < 120 or
            np.ptp(target[inlier_idx, 0]) < 70 or np.ptp(target[inlier_idx, 1]) < 50):
        raise ValueError('일치한 표식의 이동 범위가 너무 작습니다.')
    refined, _ = cv2.findHomography(source[inlier_idx], target[inlier_idx], 0)
    if refined is None or not np.isfinite(refined).all() or abs(refined[2, 2]) < 1e-9:
        raise ValueError('보정 행렬이 불안정합니다.')
    if sum(cv2.pointPolygonTest(hull, tuple(map(float, source[i])), False) >= 0 for i in test_idx) < np.ceil(len(test_idx)*.7):
        raise ValueError('검증 위치가 보정 영역 밖에 있습니다.')
    projected = cv2.perspectiveTransform(source[test_idx].reshape(-1, 1, 2), refined).reshape(-1, 2)
    errors = np.linalg.norm(projected-target[test_idx], axis=1)
    median, p90 = float(np.median(errors)), float(np.percentile(errors, 90, method='higher'))
    if not np.isfinite(errors).all() or median > 12 or p90 > 22:
        raise ValueError(f'별도 검증 실패 (중앙값 {median:.1f}px, 90% {p90:.1f}px).')
    projected_hull = cv2.perspectiveTransform(hull.reshape(-1, 1, 2), refined).reshape(-1, 2)
    if (not np.isfinite(projected_hull).all() or np.any(projected_hull[:, 0] < -32) or
            np.any(projected_hull[:, 0] > 672) or np.any(projected_hull[:, 1] < -24) or
            np.any(projected_hull[:, 1] > 504)):
        raise ValueError('보정 결과가 카메라 범위를 벗어났습니다.')
    normal = np.diag([1/640, 1/480, 1]) @ refined @ np.diag([960, 720, 1])
    normal /= normal[2, 2]
    return {'version': 1, 'method': 'printed-marker-motion-v1',
            'h': normal.reshape(-1).tolist(), 'polygon': hull.astype(float).tolist(),
            'error': median, 'validation_p90': p90, 'validation_count': len(test_idx),
            'pairs': len(pairs), 'inliers': len(inlier_idx)}


def calibrate():
    samples = DvsSamples()
    thread = threading.Thread(target=samples.run, daemon=True)
    records = []
    marker_seen = 0
    camera_samples = 0
    thread.start()
    end = time.monotonic()+DURATION
    try:
        while time.monotonic() < end:
            start = time.monotonic()
            if available_mib() < 1050:
                raise ValueError('메모리 여유가 부족해 보정을 중단했습니다.')
            marker = camera_marker()
            camera_samples += 1
            if samples.stale():
                raise ValueError('DVS 수신이 3초 이상 멈춰 보정을 중단했습니다.')
            event = samples.latest()
            if marker is not None:
                marker_seen += 1
                if event is not None and time.monotonic()-start < .5:
                    records.append((marker, event))
            samples.stop.wait(max(0, PERIOD - (time.monotonic()-start)))
    finally:
        samples.stop.set()
        thread.join(timeout=2)
    if marker_seen < 25:
        raise ValueError(f'일반 카메라에서 인쇄 표식을 충분히 찾지 못했습니다 ({marker_seen}/{camera_samples}회).')
    if len(records) < 25:
        raise ValueError('신선한 DVS 데이터가 충분하지 않습니다.')
    baseline = np.median(np.stack([grid for _, grid in records]), axis=0)
    pairs = []
    for marker, grid in records:
        center = event_centre(grid, baseline)
        if center is not None:
            pairs.append((center, marker))
    try:
        return fit_calibration(pairs)
    except ValueError as error:
        raise ValueError(f'{error} (카메라 표식 {marker_seen}/{camera_samples}회, DVS 후보 {len(pairs)}/{len(records)}회)') from error


def main():
    import fcntl  # Linux advisory lock; geometry tests also run on other hosts.
    lock_dir = Path.home() / 'motion-lab'
    lock_dir.mkdir(exist_ok=True)
    with (lock_dir / '.marker-calibration.lock').open('w') as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise ValueError('다른 보정이 이미 진행 중입니다.')
        if available_mib() < 1200:
            raise ValueError('보정에 필요한 메모리 여유가 부족합니다.')
        return calibrate()


if __name__ == '__main__':
    try:
        print(json.dumps({'ok': True, 'calibration': main()}, ensure_ascii=False, allow_nan=False))
    except Exception as error:
        print(json.dumps({'ok': False, 'error': str(error)}, ensure_ascii=False))
        sys.exit(1)
