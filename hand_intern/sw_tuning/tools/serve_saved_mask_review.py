"""Show saved masks in the existing unified UI without starting SAM or editing data."""
import argparse
from http.server import ThreadingHTTPServer
import json
from pathlib import Path
import signal
import socket
import subprocess
import sys
import time
from urllib.request import urlopen

ROOT = Path(__file__).resolve().parents[1]


def backend(dataset, port):
    import labeling_app as app

    class ReadOnlyServer(ThreadingHTTPServer):
        def __init__(self, address, handler):
            class ReadOnlyHandler(handler):
                def do_POST(self):
                    self.json({"error": "Saved-mask review is read only"}, 403)
            super().__init__(address, ReadOnlyHandler)

    # Completed job state is already stored on disk; viewing must never update it.
    app.Workflow.current = lambda self, index, expected=None: self.dataset.latest(index)
    app.ThreadingHTTPServer = ReadOnlyServer
    sys.argv = [str(ROOT / "tools/labeling_app.py"), "--dataset", dataset,
                "--port", str(port), "--config", str(ROOT / "configs/labeling_active.json")]
    app.main()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--catalog", type=Path)
    parser.add_argument("--port", type=int, default=8780)
    parser.add_argument("--backend")
    args = parser.parse_args()
    if args.backend:
        backend(args.backend, args.port)
        return
    if not args.catalog:
        parser.error("--catalog is required")
    from task_labeling_dashboard import handler_for, read_catalog
    import refilling_labeling_dashboard as original
    catalog = read_catalog(args.catalog)
    services = [(task, camera) for task in catalog["tasks"] for camera in task["cameras"]]
    for port in [args.port] + [c["port"] for _, c in services]:
        with socket.socket() as sock:
            if sock.connect_ex(("127.0.0.1", port)) == 0:
                raise RuntimeError(f"Port {port} already in use")
    base = handler_for(catalog)

    class ReviewHandler(base):
        def do_POST(self):
            self.send_error(403)

        def handle_request(self):
            if self.command == "GET" and self.path.partition("?")[0] == "/":
                if self.headers.get("Host", "").split(":")[0] not in ("localhost", "127.0.0.1"):
                    self.send_error(403)
                    return
                page = original.PAGE_PATH.read_text()
                page = page.replace("Refilling Dispenser · 세 카메라 공통 라벨링",
                                    "Target pad · 저장된 SAM 마스크 보기 (읽기 전용)")
                page = page.replace("<script>", """<style>
#save,#generate,#saveNext,.row:has(#labelScope),header>p{display:none}
canvas{pointer-events:none;cursor:default}
</style><script>""", 1)
                payload = page.encode()
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(payload)))
                self.send_header("Cache-Control", "no-store")
                self.end_headers()
                self.wfile.write(payload)
                return
            super().handle_request()

    processes = []
    server = ThreadingHTTPServer(("127.0.0.1", args.port), ReviewHandler)
    signal.signal(signal.SIGTERM, lambda *_: sys.exit(0))
    try:
        for task, camera in services:
            processes.append(subprocess.Popen([
                sys.executable, "-u", str(Path(__file__).resolve()), "--backend",
                task["dataset"], "--port", str(camera["port"])]))
        for _ in range(30):
            try:
                for _, camera in services:
                    with urlopen(f'http://127.0.0.1:{camera["port"]}/api/state', timeout=2) as r:
                        json.load(r)
                break
            except OSError:
                if any(p.poll() is not None for p in processes):
                    raise RuntimeError("Review backend exited")
                time.sleep(0.5)
        else:
            raise RuntimeError("Review backends did not become ready")
        print(f"Saved-mask review ready: http://localhost:{args.port}/", flush=True)
        server.serve_forever()
    finally:
        server.server_close()
        for process in processes:
            process.terminate()
        for process in processes:
            process.wait(timeout=10)


if __name__ == "__main__":
    main()
