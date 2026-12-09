import argparse
import base64
import json
import os
import time
from contextlib import ExitStack
from pathlib import Path, PurePosixPath
from urllib.parse import urlsplit

import cv2
import numpy as np
import paramiko
from playwright.sync_api import sync_playwright

# The deployed dashboard owns the tracker, decoding, freshness checks and fallback.
SNAPSHOT = """async () => {
    const now = performance.now(), roi = currentRegion(), d = window.motionDvs;
    const select = policy => MotionRegion.selectRegion(policy, motionTracker, rgbBounds, now,
                                                       $('flip-x').checked, $('flip-y').checked);
    const continuous = select('continuous'), grid = select('grid'), directional = select('directional');
    const adaptive = select('adaptive');
    const age = d ? performance.now() - d.received : null;
    const meta = d?.metadata;
    const start = performance.now();
    let jpeg;
    if (window.benchFrame) {
        jpeg = window.benchFrame.toDataURL('image/jpeg',0.95).split(',')[1];
    } else {
        const response = await fetch('/camera', {cache:'no-store', signal:AbortSignal.timeout(2500)});
        if (!response.ok) throw Error('camera HTTP ' + response.status);
        const bytes = new Uint8Array(await response.arrayBuffer());
        let s = '';
        for (let i = 0; i < bytes.length; i += 4096)
            s += String.fromCharCode(...bytes.subarray(i, i+4096));
        jpeg = btoa(s);
    }
    return {roi, directional, continuous, grid, adaptive, id: meta?.snapshot_id, good: !!(meta?.has_frame && meta?.state === 'live'
        && meta?.last_good_age < 0.5 && age < 450), fetch_ms: performance.now()-start, jpeg};
}"""


def foreground_coverage(background, gray, roi):
    sample = {}
    small = cv2.resize(gray, (320, 240), interpolation=cv2.INTER_AREA)
    mask = background.apply(cv2.GaussianBlur(small, (5,5), 0), learningRate=0.04)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((3,3), np.uint8))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((5,5), np.uint8))
    count, labels, stats, _ = cv2.connectedComponentsWithStats(mask)
    # All sizeable foreground components, including those outside the crop.
    ids = [i for i in range(1, count) if stats[i, cv2.CC_STAT_AREA] >= 120]
    active = np.isin(labels, ids) if ids else np.zeros_like(mask, bool)
    fraction = float(active.mean())
    sample['rgb_motion'] = bool(ids) and fraction < .45
    sample['global_change'] = fraction >= .45
    sample['motion_covered'] = None
    if roi and sample['rgb_motion']:
        x,y,r,b = (np.asarray(roi)*[320,240,320,240]).astype(int)
        sample['motion_covered'] = float(active[y:b,x:r].sum()/active.sum())
    return sample


def main():
    parser = argparse.ArgumentParser(description='Measure the live dashboard selection against independent RGB motion.')
    parser.add_argument('url')
    parser.add_argument('seconds', type=int)
    parser.add_argument('remote_dir', help='Existing private /dev/shm directory on Jetson')
    parser.add_argument('output', type=Path, help='JSONL metadata only')
    parser.add_argument('--ssh-user', required=True)
    parser.add_argument('--frame-stride', type=int, default=12, help='Save a replay image every N samples')
    parser.add_argument('--grid', action='store_true', help='Select grid crops and label the exact preview used by the selector')
    args = parser.parse_args()
    if args.frame_stride < 1:
        parser.error('--frame-stride must be positive')
    directory = PurePosixPath(args.remote_dir)
    if PurePosixPath('/dev/shm') not in directory.parents or '..' in directory.parts:
        raise ValueError('Expected a private RAM directory')
    aruco = cv2.aruco.ArucoDetector(cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50))
    background = cv2.createBackgroundSubtractorMOG2(history=100, varThreshold=24, detectShadows=False)
    last_marker = None
    with ExitStack() as stack:
        log = stack.enter_context(args.output.open('x', encoding='utf-8', buffering=1))
        ssh = stack.enter_context(paramiko.SSHClient())
        ssh.load_system_host_keys()
        ssh.connect(urlsplit(args.url).hostname, username=args.ssh_user,
                    password=os.getenv('JETSON_BENCH_PASSWORD'), timeout=5)
        sftp = stack.enter_context(ssh.open_sftp())
        pw = stack.enter_context(sync_playwright())
        browser = pw.chromium.launch(channel='msedge', headless=True, args=['--no-proxy-server'])
        stack.callback(browser.close)
        page = browser.new_page()
        page.goto(args.url, wait_until='domcontentloaded')
        page.wait_for_function('window.motionCamera?.status?.camera_on && window.motionDvs')
        if args.grid:
            page.get_by_text('시야 보정', exact=True).click()
            page.locator('#grid-crop').check()
            page.evaluate("""() => {
                const canvas = document.createElement('canvas');
                const observe = rgbBounds.observe.bind(rgbBounds);
                rgbBounds.observe = (rgba,now) => {
                    observe(rgba,now);
                    const img = $('cam');
                    if (canvas.width !== img.naturalWidth || canvas.height !== img.naturalHeight) {
                        canvas.width = img.naturalWidth; canvas.height = img.naturalHeight;
                    }
                    canvas.getContext('2d').drawImage(img,0,0);
                    window.benchFrame = canvas;
                };
            }""")
            page.wait_for_function('window.benchFrame?.width > 0')
        saved = 0
        start = time.monotonic()
        for tick in range(-8, args.seconds*4):
            time.sleep(max(0, start + (tick+8)/4 - time.monotonic()))
            try:
                sample = page.evaluate(SNAPSHOT)
                jpeg = base64.b64decode(sample.pop('jpeg'))
                gray = cv2.imdecode(np.frombuffer(jpeg, np.uint8), cv2.IMREAD_GRAYSCALE)
                roi = sample['roi']
                sample.update(foreground_coverage(background, gray, roi))
                corners, markers, _ = aruco.detectMarkers(gray)
                marker = next((c.reshape(4,2)/[gray.shape[1],gray.shape[0]]
                               for c,m in zip(corners, markers.ravel() if markers is not None else []) if m==0), None)
                sample['marker_seen'] = marker is not None
                sample['marker_moving'] = False
                sample['marker_inside'] = None
                if marker is not None:
                    sample['marker_box'] = [*marker.min(0), *marker.max(0)]
                    center = marker.mean(0)
                    if last_marker is not None and tick-last_marker[0] <= 2:
                        sample['marker_moving'] = bool(np.linalg.norm((center-last_marker[1])*[640,480]) >= 3)
                    last_marker = (tick, center)
                    if roi:
                        sample['marker_inside'] = bool(np.all(marker >= roi[:2]) and np.all(marker <= roi[2:]))
                if tick >= 0:
                    sample['tick'] = tick
                    sample['t_s'] = round(time.monotonic()-start-2, 3)
                    if tick % args.frame_stride == 0:
                        name = args.output.stem + '-' + str(tick) + '.jpg'
                        with sftp.open(args.remote_dir + '/' + name, 'wb') as dest:
                            dest.write(jpeg)
                        sample['image'] = name
                    log.write(json.dumps(sample) + '\n')
                    saved += 1
            except Exception as err:
                print('missing', tick, str(err)[:180], flush=True)
        if saved != args.seconds * 4:
            raise RuntimeError(f'Recorded {saved}/{args.seconds * 4} samples; see missing ticks above')


if __name__ == '__main__':
    main()
