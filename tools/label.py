"""Local labelling page for the eval set. Standard library only (runs on macOS's Python 3.9).

    python3 tools/label.py            # then open http://127.0.0.1:8765

Each answer is appended to evals/labels.jsonl; the latest answer for a clip wins, so you can
go back and change one. The page never shows whether the system matched a clip.
"""

import json
import os
import sys
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import unquote

ROOT = Path(__file__).resolve().parent.parent
LABELING = ROOT / "labeling"
LABELS = ROOT / "evals" / "labels.jsonl"
ITEMS = "items.json"
MIN_WATCH = 0.8  # seconds a clip must be on screen before an answer counts
PORT = 8765
ANSWERS = {"yes", "no", "unsure"}


def load_labels():
    latest = {}
    if LABELS.exists():
        for line in LABELS.read_text().splitlines():
            if line.strip():
                row = json.loads(line)
                latest[row["query_id"] + "|" + row["scenario_id"]] = row["answer"]
    return latest


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def _send(self, code, body, ctype="application/json"):
        data = body if isinstance(body, bytes) else body.encode()
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(data)

    def _local(self) -> bool:
        """Only this page may talk to the server. Another site open in the same browser can send a
        request here, but its Origin header names that site; a DNS-rebinding page shows in Host."""
        port = self.server.server_address[1]
        ok = {f"127.0.0.1:{port}", f"localhost:{port}"}
        origin = self.headers.get("Origin")
        if origin is not None and origin.removeprefix("http://") not in ok:
            return False
        return self.headers.get("Host", "") in ok

    def do_GET(self):
        if not self._local():
            return self._send(403, '{"error": "only the labelling page can use this server"}')
        path = unquote(self.path.split("?")[0])
        if path == "/":
            return self._send(200, (Path(__file__).parent / "label.html").read_bytes(), "text/html; charset=utf-8")
        if path == "/api/state":
            items = json.loads((LABELING / ITEMS).read_text())
            return self._send(200, json.dumps({"items": items, "labels": load_labels(), "min_watch": MIN_WATCH,
                                               "file": str(LABELS.relative_to(ROOT)) if LABELS.is_relative_to(ROOT) else str(LABELS)}))
        if path.startswith("/clips/") and path.endswith(".gif") and "/" not in path[len("/clips/"):]:
            f = LABELING / "clips" / path[len("/clips/"):]
            if f.is_file():
                return self._send(200, f.read_bytes(), "image/gif")
        self._send(404, '{"error": "not found"}')

    def do_POST(self):
        if self.path != "/api/label":
            return self._send(404, '{"error": "not found"}')
        if not self._local():
            return self._send(403, '{"error": "only the labelling page can use this server"}')
        if self.headers.get("Content-Type", "").split(";")[0].strip() != "application/json":
            return self._send(400, '{"error": "bad request"}')  # a plain form post from another page lands here
        try:
            body = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))))
            row = {"query_id": str(body["query_id"]), "scenario_id": str(body["scenario_id"]),
                   "answer": str(body["answer"]), "at": time.strftime("%Y-%m-%dT%H:%M:%S")}
            if "seconds_on_clip" in body:
                row["seconds_on_clip"] = round(float(body["seconds_on_clip"]), 1)
            if "start" in body or "end" in body:  # when the event happens, set 3 timing items
                row["start"], row["end"] = round(float(body["start"]), 1), round(float(body["end"]), 1)
                if not 0 <= row["start"] <= row["end"] <= 11:
                    raise ValueError("times")
        except (ValueError, KeyError, TypeError):
            return self._send(400, '{"error": "bad request"}')
        if row["answer"] not in ANSWERS:
            return self._send(400, '{"error": "answer must be yes, no or unsure"}')
        LABELS.parent.mkdir(parents=True, exist_ok=True)
        with LABELS.open("a") as f:
            f.write(json.dumps(row) + "\n")
            f.flush()
            os.fsync(f.fileno())  # saved before we say so
        self._send(200, '{"saved": true}')


def main():
    global ITEMS, LABELS, MIN_WATCH
    if "--audit" in sys.argv:
        # Second-opinion pass: same page, a different clip list and its own answer file.
        ITEMS, LABELS = "audit_items.json", ROOT / "evals" / "labels_audit.jsonl"
    if "--pool" in sys.argv:
        # Held-out set 2 (evals/pool_set/PLAN.md), all 250 clips: each has to play through once (11 s).
        ITEMS, LABELS, MIN_WATCH = "pool_items.json", ROOT / "evals" / "pool_set" / "labels_person.jsonl", 11.0
    if "--pool-adjudicate" in sys.argv:
        # Clips where Claude and the person disagree or either said unsure (scripts/score_pool_set.py).
        ITEMS, LABELS, MIN_WATCH = "pool_adjudicate_items.json", ROOT / "evals" / "pool_set" / "labels_adjudicated.jsonl", 11.0
    if "--set3" in sys.argv:
        # Held-out set 3 (evals/pool_set_3/PLAN.md): more matches, recall, timing, cut-in misses.
        ITEMS, LABELS, MIN_WATCH = "set3_items.json", ROOT / "evals" / "pool_set_3" / "labels_person.jsonl", 11.0
    if not (LABELING / ITEMS).exists():
        sys.exit(f"labeling/{ITEMS} not found: run the script that makes it first")
    server = ThreadingHTTPServer(("127.0.0.1", PORT), Handler)
    print(f"Labelling page: http://127.0.0.1:{PORT}  (Ctrl-C to stop; answers are saved as you go)")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
