"""Task catalog adapter for the existing unified camera page and SAM worker."""
import argparse
from http.server import ThreadingHTTPServer
import json
import os
from pathlib import Path
import re
import subprocess
import sys

import refilling_labeling_dashboard as original

ROOT = Path(__file__).resolve().parents[1]


def read_catalog(path):
    catalog = json.loads(Path(path).read_text())
    ids, ports, routes = set(), set(), set()
    for task in service_tasks(catalog):
        key = task['id']
        if not re.fullmatch(r'[a-zA-Z0-9_-]+', key) or key in ids:
            raise ValueError(f'Invalid/duplicate task ID: {key}')
        ids.add(key)
        task['dataset'] = str((ROOT / task['dataset']).resolve())
        camera_keys = set()
        for camera in task['cameras']:
            name = camera['key']
            route = f'/{key}_{name}'
            if name not in ('head', 'left', 'right') or name in camera_keys or route in routes:
                raise ValueError(f'Invalid/duplicate camera route: {route}')
            if camera['port'] in ports or camera['port'] == 8770:
                raise ValueError(f'Duplicate/reserved port: {camera["port"]}')
            camera_keys.add(name)
            ports.add(camera['port'])
            routes.add(route)
            camera['route'] = route
        if not camera_keys:
            raise ValueError(f'No cameras: {key}')
    if catalog['default_task'] not in {task['id'] for task in catalog['tasks']}:
        raise ValueError('Unknown default task')
    return catalog


def service_tasks(catalog):
    return catalog['tasks'] + ([catalog['legacy_task']] if catalog.get('legacy_task') else [])


def handler_for(catalog):
    original.PAGE_PATH = Path(__file__).with_name("refilling_labeling_page.html")
    original.CAMERAS.clear()
    alias_id = catalog.get('legacy_task', {}).get('id', catalog['default_task'])
    for task in service_tasks(catalog):
        for camera in task['cameras']:
            destination = (camera['port'], camera['label'])
            original.CAMERAS[camera['route'].lstrip('/')] = destination
            if task['id'] == alias_id:
                original.CAMERAS[camera['key']] = destination

    class Handler(original.Handler):
        def send_error(self, code, message=None, explain=None):
            # A forwarded malformed request can fail before handle_request runs.
            # Keep parser/proxy errors machine-readable and close the rejected connection.
            payload = json.dumps({'error': self.responses.get(code, ('HTTP error',))[0],
                                  'status': code,
                                  'retryable': code in (400, 408, 429, 500, 501, 502, 503, 504)}).encode()
            self.send_response(code)
            self.send_header('Content-Type', 'application/json')
            self.send_header('Content-Length', str(len(payload)))
            self.send_header('Connection', 'close')
            self.end_headers()
            self.close_connection = True
            if getattr(self, 'command', None) != 'HEAD':
                self.wfile.write(payload)

        def handle_request(self):
            if self.command == 'GET' and self.path.partition('?')[0] == '/':
                # Task selection is a browser query; the legacy page handler expects '/'.
                self.path = '/'
            if self.path == '/api/catalog' and self.command == 'GET':
                if self.headers.get('Host', '').split(':')[0] not in ('localhost', '127.0.0.1'):
                    self.send_error(403)
                    return
                payload = json.dumps(catalog).encode()
                self.send_response(200)
                self.send_header('Content-Type', 'application/json')
                self.send_header('Content-Length', str(len(payload)))
                self.send_header('Cache-Control', 'no-store')
                self.end_headers()
                self.wfile.write(payload)
                return
            super().handle_request()
    return Handler


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--catalog', default=str(ROOT / 'configs/labeling_tasks.json'))
    args = parser.parse_args()
    catalog = read_catalog(args.catalog)
    server = ThreadingHTTPServer(('127.0.0.1', 8770), handler_for(catalog))
    with (ROOT / 'logs/labeling_sam.log').open('a') as log:
        worker = subprocess.Popen([sys.executable, '-u', str(ROOT / 'tools/labeling_sam_worker.py'),
                                   '--socket', str(ROOT / 'logs/labeling_sam.sock'),
                                   '--runtime', str(ROOT / 'configs/labeling_runtime.json'),
                                   '--parent', str(os.getpid())], stdout=log, stderr=subprocess.STDOUT)
        print('Task 905 + 943 labeling: http://127.0.0.1:8770/', flush=True)
        try:
            server.serve_forever()
        finally:
            server.server_close()
            worker.terminate()
            try:
                worker.wait(timeout=10)
            except subprocess.TimeoutExpired:
                worker.kill()
                worker.wait()
            (ROOT / 'logs/labeling_sam.sock').unlink(missing_ok=True)


if __name__ == '__main__':
    main()
