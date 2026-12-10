"""Exercise real HTTP routing and same-numbered episode seed isolation, without SAM."""
from http.server import ThreadingHTTPServer
import json
import os
from pathlib import Path
import socket
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from urllib.error import HTTPError
from urllib.request import Request, urlopen

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'tools'))
from task_labeling_dashboard import handler_for


def available_port():
    with socket.socket() as sock:
        sock.bind(('127.0.0.1', 0))
        return sock.getsockname()[1]


def call(base, path, body=None, token=None):
    headers = {'Content-Type': 'application/json'}
    if token:
        headers['X-Label-Token'] = token
    request = Request(base + path, data=None if body is None else json.dumps(body).encode(), headers=headers)
    with urlopen(request, timeout=10) as response:
        return json.load(response)


class TaskLabelingTest(unittest.TestCase):
    def test_seeds_and_tokens_are_isolated_by_task(self):
        processes = []
        server = None
        with tempfile.TemporaryDirectory() as directory:
            folder = Path(directory)
            try:
                tasks = []
                for task_id, side in [('task000905', 'right'), ('task000943', 'left')]:
                    data = folder / task_id
                    (data / 'meta').mkdir(parents=True)
                    instruction = f'Pick up the pad with the {side} hand.'
                    (data / 'meta/info.json').write_text(json.dumps({'fps': 30, 'video_path': 'video.mp4'}))
                    (data / 'meta/episodes.jsonl').write_text(json.dumps({'episode_index': 0, 'length': 2, 'tasks': [instruction]}) + '\n')
                    writer = cv2.VideoWriter(str(data / 'video.mp4'), cv2.VideoWriter_fourcc(*'mp4v'), 30, (64, 64))
                    for _ in range(2):
                        writer.write(np.zeros((64, 64, 3), np.uint8))
                    writer.release()
                    config = folder / f'{task_id}.json'
                    config.write_text(json.dumps({'dataset': str(data), 'render_review_video': False}))
                    port = available_port()
                    process = subprocess.Popen([sys.executable, str(ROOT / 'tools/labeling_app.py'), '--config', str(config), '--port', str(port)], cwd=ROOT, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
                    processes.append(process)
                    task = {'id': task_id, 'label': task_id, 'dataset': str(data), 'instruction': instruction,
                            'labels': ['target_pad_package', side + '_gripper'],
                            'cameras': [{'key': 'head', 'label': 'head', 'port': port, 'route': '/' + task_id + '_head'}]}
                    tasks.append(task)
                    for attempt in range(100):
                        try:
                            call(f'http://127.0.0.1:{port}', '/api/server')
                            break
                        except OSError:
                            if process.poll() is not None or attempt == 99:
                                self.fail('Temporary camera backend did not start')
                            time.sleep(.1)
                catalog = {'default_task': 'task000943', 'tasks': tasks}
                server = ThreadingHTTPServer(('127.0.0.1', 0), handler_for(catalog))
                thread = threading.Thread(target=server.serve_forever, daemon=True)
                thread.start()
                base = f'http://127.0.0.1:{server.server_port}'
                self.assertEqual(call(base, '/api/catalog'), catalog)
                tokens = {}
                for task in tasks:
                    route = task['cameras'][0]['route']
                    self.assertEqual(call(base, route + '/api/state')['dataset'], task['dataset'])
                    tokens[task['id']] = call(base, route + '/api/server')['token']
                    name = 'right_gripper' if task['id'] == 'task000905' else 'left_gripper'
                    seed = {'schema_version': 2, 'episode': 0, 'camera': 'observation.images.rgb.cam_left_head',
                            'frame': 0, 'width': 64, 'height': 64, 'instruction': task['instruction'],
                            'objects': [{'id': 1, 'name': name, 'prompts': [{'frame': 0, 'points': [[20, 20]], 'labels': [1]}]}]}
                    call(base, route + '/api/seed', seed, tokens[task['id']])
                for task in tasks:
                    saved = call(base, task['cameras'][0]['route'] + '/api/seed?episode=0')
                    expected = 'right_gripper' if task['id'] == 'task000905' else 'left_gripper'
                    self.assertEqual(saved['objects'][0]['name'], expected)
                self.assertEqual(call(base, '/head/api/seed?episode=0')['objects'][0]['name'], 'left_gripper')
                with self.assertRaises(HTTPError) as rejected:
                    call(base, '/task000943_head/api/seed', {}, tokens['task000905'])
                self.assertEqual(rejected.exception.code, 403)
                # Reproduce the control-byte prefixes seen in the forwarded live requests.
                for prefix, status in [(b'\t' + b'\x00' * 12, 501), ((b'\t' + b'\x00' * 12) * 2, 400)]:
                    with socket.create_connection(('127.0.0.1', server.server_port), timeout=5) as connection:
                        connection.sendall(prefix + b'GET /task000943_head/api/job?episode=0 HTTP/1.1\r\nHost: 127.0.0.1\r\nConnection: close\r\n\r\n')
                        chunks = []
                        while chunk := connection.recv(65536):
                            chunks.append(chunk)
                    headers, _, payload = b''.join(chunks).partition(b'\r\n\r\n')
                    self.assertIn(str(status).encode(), headers.splitlines()[0])
                    self.assertIn(b'Content-Type: application/json', headers)
                    self.assertTrue(json.loads(payload)['retryable'])
                if os.environ.get('SH5_BROWSER_TEST') == '1':
                    from playwright.sync_api import sync_playwright
                    with sync_playwright() as playwright:
                        browser = playwright.chromium.launch(headless=True, args=['--no-sandbox'])
                        page = browser.new_page()
                        errors, dialogs = [], []
                        initial_failures = []
                        def initial_failure(route):
                            initial_failures.append(route.request.url)
                            if len(initial_failures) == 1:
                                route.fulfill(status=501, content_type='text/html', body='<!DOCTYPE html><html>Error</html>')
                            else:
                                route.continue_()
                        page.route('**/task000943_head/api/job?*', initial_failure)
                        page.on('pageerror', lambda error: errors.append(str(error)))
                        page.on('dialog', lambda dialog: (dialogs.append(dialog.type), dialog.dismiss()))
                        page.goto(base)
                        page.wait_for_function('!document.querySelector("#save").disabled')
                        self.assertGreaterEqual(len(initial_failures), 2)
                        self.assertEqual(page.locator('#task').input_value(), 'task000943')
                        page.locator('canvas').first.click(position={'x': 20, 'y': 20})
                        page.locator('#task').select_option('task000905')
                        page.wait_for_timeout(300)
                        self.assertIn('beforeunload', dialogs)
                        self.assertEqual(page.locator('#task').input_value(), 'task000943')
                        page.locator('#undo').click()
                        page.locator('#task').select_option('task000905')
                        page.wait_for_url('**/?task=task000905')
                        page.wait_for_function('!document.querySelector("#save").disabled')
                        self.assertIn('right_gripper', page.locator('#labelSelect').inner_text())
                        self.assertNotIn('left_gripper', page.locator('#labelSelect').inner_text())
                        failures = []
                        def fail_three_polls(route):
                            failures.append(route.request.url)
                            if len(failures) <= 3:
                                route.fulfill(status=501, content_type='text/html', body='<!DOCTYPE html><html>Error</html>')
                            else:
                                route.continue_()
                        page.route('**/task000905_head/api/job?*', fail_three_polls)
                        page.wait_for_function('document.querySelector("#message").textContent.startsWith("진행 상태 확인 실패:")')
                        self.assertIn('HTTP 501', page.locator('#message').inner_text())
                        self.assertNotIn('Unexpected token', page.locator('#message').inner_text())
                        page.wait_for_function('document.querySelector("#message").textContent.includes("연결이 복구")')
                        self.assertNotIn('error', page.locator('#message').get_attribute('class') or '')
                        post_attempts = []
                        def fail_save(route):
                            post_attempts.append(route.request.method)
                            route.fulfill(status=501, content_type='text/html', body='<!DOCTYPE html><html>Error</html>')
                        page.route('**/task000905_head/api/seed', fail_save)
                        error = page.evaluate('async()=>{try{await api(cameras[0],"/api/seed",{test:true});return ""}catch(e){return e.message}}')
                        self.assertIn('HTTP 501', error)
                        self.assertEqual(post_attempts, ['POST'])
                        self.assertEqual(errors, [])
                        browser.close()
            finally:
                if server:
                    server.shutdown()
                    server.server_close()
                for process in processes:
                    process.terminate()
                    process.wait(timeout=10)


if __name__ == '__main__':
    unittest.main()
