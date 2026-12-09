"""Relay the local camera's streaming description without reopening the device."""
import json
import configparser
import math
import subprocess
import sys
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

MAX_REQUEST = 16 * 1024
DEFAULT_PROMPT = '주요 사물의 색·모양과 위치를 짧은 한국어 두 문장으로 묘사해. 확실히 보이는 것만.'
OVERVIEW_LONG_EDGE = 320
DEFAULT_MODEL = 'Qwen3.5-4B'
MODEL_PRESETS = Path.home() / 'vlm-webcam' / 'vision-models.ini'
# Matched pixel density reduced Qwen input tokens on the paired replay.
# New profiles retain crop detail until their token behavior is measured.
AUTO_OVERVIEW = {'Qwen3.5-4B': 'frame320'}


def model_catalog():
    if not MODEL_PRESETS.exists():
        return [DEFAULT_MODEL]
    presets = configparser.ConfigParser(interpolation=None)
    presets.read_string('[registry]\n' + MODEL_PRESETS.read_text(encoding='utf-8'))
    return [name for name in presets.sections() if name not in ('registry', '*')
            and 'model' in presets[name] and 'mmproj' in presets[name]]


def list_models(handler):
    try:
        data = {'models': model_catalog(), 'default': DEFAULT_MODEL}
        handler.respond(200, 'application/json', json.dumps(data).encode())
    except (OSError, configparser.Error):
        handler.respond(503, 'application/json', b'{"error":"Model presets unavailable"}')


def marker_calibration(handler):
    origin = handler.headers.get('Origin')
    if origin and origin != 'http://' + str(handler.headers.get('Host')):
        return handler.respond(403, 'application/json', b'{"error":"Origin rejected"}')
    try:
        lines = Path('/proc/meminfo').read_text().splitlines()
        available = int(next(line.split()[1] for line in lines if line.startswith('MemAvailable:'))) / 1024
        if available < 1350:
            return handler.respond(503, 'application/json', b'{"ok":false,"error":"Insufficient memory"}')
        length = int(handler.headers.get('Content-Length', '0'))
        if length < 0 or length > 1024:
            raise ValueError('Invalid request size')
        handler.rfile.read(length)
        result = subprocess.run([sys.executable, str(Path(__file__).with_name('marker_calibration.py'))],
                                capture_output=True, timeout=35, check=False)
        payload = json.loads(result.stdout)
        if not isinstance(payload, dict) or not isinstance(payload.get('ok'), bool):
            raise ValueError('Invalid calibration result')
        return handler.respond(200 if payload['ok'] else 422, 'application/json',
                               json.dumps(payload, ensure_ascii=False).encode('utf-8'))
    except subprocess.TimeoutExpired:
        return handler.respond(504, 'application/json', b'{"ok":false,"error":"Calibration timed out"}')
    except (ValueError, OSError, json.JSONDecodeError):
        return handler.respond(503, 'application/json', b'{"ok":false,"error":"Calibration unavailable"}')


def relay(handler):
    if handler.path.split('?', 1)[0] != '/describe':
        return handler.respond(404, 'text/plain', b'Not found')
    origin = handler.headers.get('Origin')
    host = handler.headers.get('Host')
    if origin and origin != 'http://' + str(host):
        return handler.respond(403, 'application/json', b'{"error":"Origin rejected"}')
    try:
        length = int(handler.headers.get('Content-Length', '0'))
        if length <= 0 or length > MAX_REQUEST:
            raise ValueError('Invalid request size')
        if handler.headers.get_content_type() != 'application/json':
            raise ValueError('Expected JSON')
        body = json.loads(handler.rfile.read(length))
        if not isinstance(body, dict) or not isinstance(body.get('prompt', ''), str):
            raise ValueError('Invalid request')
        prompt = body.get('prompt', '').strip()[:1200]
        parameters = {'prompt': prompt or DEFAULT_PROMPT, 'max_tokens': 96}
        model = body.get('model', DEFAULT_MODEL)
        if model not in model_catalog():
            raise ValueError('Unknown model')
        parameters['model'] = model
        sampling = body.get('sampling', 'auto')
        if sampling not in ('auto', 'native', 'frame320', 'region320'):
            raise ValueError('Unknown sampling mode')
        if sampling == 'auto':
            sampling = 'native' if prompt else AUTO_OVERVIEW.get(model, 'region320')
        if sampling in ('frame320', 'region320'):
            parameters['overview_long_edge'] = OVERVIEW_LONG_EDGE
        if sampling == 'frame320':
            parameters['match_full_scale'] = True
        roi = body.get('roi')
        if roi is not None:
            if (not isinstance(roi, list) or len(roi) != 4 or
                    not all(type(v) in (int, float) and 0 <= v <= 1 and math.isfinite(v) for v in roi) or
                    roi[2] <= roi[0] or roi[3] <= roi[1]):
                raise ValueError('Invalid region')
            parameters['roi'] = roi
        payload = json.dumps(parameters, ensure_ascii=False).encode('utf-8')
    except (OSError, configparser.Error):
        return handler.respond(503, 'application/json', b'{"error":"Model presets unavailable"}')
    except (ValueError, UnicodeError, json.JSONDecodeError):
        return handler.respond(400, 'application/json', b'{"error":"Invalid request"}')

    request = Request('http://127.0.0.1:8093/api/describe', data=payload,
                      headers={'Content-Type': 'application/json'}, method='POST')
    sent_headers = False
    try:
        with urlopen(request, timeout=180) as upstream:
            handler.send_response(200)
            handler.send_header('Content-Type', 'application/x-ndjson; charset=utf-8')
            handler.send_header('Cache-Control', 'no-store')
            handler.send_header('Connection', 'close')
            handler.end_headers()
            sent_headers = True
            handler.close_connection = True
            for line in upstream:
                handler.wfile.write(line)
                handler.wfile.flush()
    except HTTPError as error:
        handler.respond(error.code, 'application/json', error.read(MAX_REQUEST))
    except (BrokenPipeError, ConnectionResetError):
        pass  # Closing the upstream cancels a disconnected client's generation.
    except (URLError, TimeoutError, OSError):
        if not sent_headers:
            handler.respond(503, 'application/json', b'{"error":"Model unavailable"}')
