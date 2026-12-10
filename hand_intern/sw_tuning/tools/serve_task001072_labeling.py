"""Serve the existing head-camera point editor for Task 1072."""
import json
from http.server import ThreadingHTTPServer

import refilling_labeling_dashboard as dashboard
from task_labeling_dashboard import ROOT, handler_for, read_catalog


if __name__ == "__main__":
    catalog = read_catalog(ROOT / "configs/labeling_task001072_head.json")
    handler = handler_for(catalog)
    template = (ROOT / "tools/labeling_task001072_original.html").read_text()
    page = ROOT / "logs/labeling_task001072_head.html"
    page.write_text(template.replace("__LABEL_NAMES__", json.dumps(catalog["tasks"][0]["labels"], ensure_ascii=False)))
    dashboard.PAGE_PATH = page
    with ThreadingHTTPServer(("127.0.0.1", 8820), handler) as server:
        server.serve_forever()
