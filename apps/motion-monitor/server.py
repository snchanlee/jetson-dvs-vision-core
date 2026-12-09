"""Local-network dashboard for the existing Jetson DVS and webcam services."""
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.request import urlopen
from urllib.error import URLError
import json
import os
from description_proxy import relay, marker_calibration, list_models

ROOT = Path(__file__).resolve().parent
HOST = os.environ.get('MOTION_LAB_BIND', '127.0.0.1')
PORT = int(os.environ.get('MOTION_LAB_PORT', '8092'))


class Handler(BaseHTTPRequestHandler):
    def log_request(self, code='-', size='-'):
        # These endpoints are polled several times per second by each viewer.
        if str(code) == '200' and self.path.split('?', 1)[0] in ('/dvs', '/dvs-frame', '/camera', '/camera-status'):
            return
        super().log_request(code, size)

    def do_GET(self):
        if self.path.split('?', 1)[0] == '/analysis-models':
            return list_models(self)
        if self.path.split('?', 1)[0] == '/marker.svg':
            try:
                return self.respond(200, 'image/svg+xml', (ROOT / 'marker.svg').read_bytes())
            except OSError:
                return self.respond(404, 'text/plain', b'Marker unavailable')
        if self.path.split('?', 1)[0] == '/calibration':
            try:
                return self.respond(200, 'application/json', (ROOT / 'calibration-benchmark.json').read_bytes())
            except OSError:
                return self.respond(404, 'application/json', b'{"error":"Calibration unavailable"}')
        routes = {
            '/dvs': ('http://127.0.0.1:8091/stats.json', 'application/json'),
            '/dvs-frame': ('http://127.0.0.1:8091/frame', 'application/octet-stream'),
            '/camera': ('http://127.0.0.1:8093/frame-raw.jpg', 'image/jpeg'),
            '/camera-status': ('http://127.0.0.1:8093/api/status', 'application/json'),
        }
        if self.path.split('?')[0] in ('/fusion.js', '/spatial.js', '/motion-region.js'):
            filename = self.path.split('?')[0][1:]
            self.respond(200, 'application/javascript; charset=utf-8', (ROOT / filename).read_bytes())
            return
        if self.path.split('?')[0] == '/':
            self.respond(200, 'text/html; charset=utf-8', (ROOT / 'index.html').read_bytes())
            return
        route = routes.get(self.path.split('?')[0])
        if not route:
            self.respond(404, 'text/plain', b'Not found')
            return
        try:
            with urlopen(route[0], timeout=2) as response:
                self.respond(200, route[1], response.read(2_000_000))
        except (URLError, TimeoutError, OSError) as error:
            self.respond(503, 'application/json', json.dumps({'error': str(error)}).encode())

    def do_POST(self):
        if self.path.split('?', 1)[0] == '/calibrate-marker':
            marker_calibration(self)
        else:
            relay(self)

    def respond(self, status, mime, body):
        self.send_response(status)
        self.send_header('Content-Type', mime)
        self.send_header('Content-Length', str(len(body)))
        self.send_header('Cache-Control', 'no-store')
        self.end_headers()
        try:
            self.wfile.write(body)
        except (BrokenPipeError, ConnectionResetError):
            pass


if __name__ == '__main__':
    ThreadingHTTPServer((HOST, PORT), Handler).serve_forever()
