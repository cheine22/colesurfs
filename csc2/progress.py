"""CSC2 — progress of the long jobs (backfills, feature build, training).

Each job owns one small JSON file under `.csc2_data/build/`, replaced whole on
every report, so a reader never sees half a file and no two jobs share one.
`python -m csc2.progress` prints them as bars; `--serve` also puts
`progress.html` on a port for a browser.
"""

from __future__ import annotations

import json
import os
import sys
import tempfile
import time
from pathlib import Path

from csc2.schema import CSC2_DATA_DIR

BUILD_DIR = CSC2_DATA_DIR / "build"

# Display order; a job not listed here is shown after these.
STAGES = [
    ("gfs",      "GFS runs: swell, wind sea and wind, whole western Atlantic"),
    ("ecmwf",    "ECMWF runs: wind and pressure"),
    ("gfs_msl",  "GFS runs: pressure"),
    ("euro",     "EURO swell runs at the chain of buoys"),
    ("obs",      "Buoy readings along the chain"),
    ("features", "Training table"),
    ("train",    "Training and held-out scoring"),
]


class Job:
    """Progress of one job. `tick()` as units finish; it writes at most every
    `every` seconds, and always on the last unit."""

    def __init__(self, key: str, total: int, unit: str = "runs", every: float = 3.0):
        self.key, self.total, self.unit, self.every = key, int(total), unit, every
        self.done = 0
        self.before = 0          # units already finished when the job started: not part of its rate
        self.failed = 0
        self.t0 = time.time()
        self._last = 0.0
        self.note = ""
        self.write("running")

    def tick(self, n: int = 1, failed: int = 0, note: str | None = None) -> None:
        self.done += n
        self.failed += failed
        if note is not None:
            self.note = note
        if time.time() - self._last >= self.every or self.done >= self.total:
            self.write("running" if self.done < self.total else "done")

    def skip(self, n: int, note: str | None = None) -> None:
        """Count units that were already done before this job began."""
        self.done += n
        self.before += n
        if note is not None:
            self.note = note
        self.write("running" if self.done < self.total else "done")

    def finish(self, state: str = "done", note: str | None = None) -> None:
        if note is not None:
            self.note = note
        self.write(state)

    def write(self, state: str) -> None:
        now = time.time()
        self._last = now
        el = max(now - self.t0, 1e-6)
        rate = (self.done - self.before) / el
        left = max(self.total - self.done, 0)
        report(self.key, state=state, done=self.done, total=self.total, unit=self.unit,
               failed=self.failed, started=self.t0, updated=now,
               per_min=round(rate * 60, 2),
               eta_s=(round(left / rate) if rate > 0 and state == "running" else None),
               note=self.note)


def report(key: str, **fields) -> None:
    BUILD_DIR.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=BUILD_DIR, prefix=f".{key}.", suffix=".tmp")
    try:
        with os.fdopen(fd, "w") as f:
            json.dump({"key": key, **fields}, f)
        os.replace(tmp, BUILD_DIR / f"{key}.json")
    except OSError:
        if os.path.exists(tmp):
            os.unlink(tmp)


def set_state(key: str, state: str, note: str | None = None) -> None:
    """Change a job's state from outside it (a paused or cancelled backfill)."""
    try:
        d = json.loads((BUILD_DIR / f"{key}.json").read_text())
    except (OSError, ValueError):
        d = {"key": key, "done": 0, "total": 0}
    d.update(state=state, updated=time.time(), eta_s=None)
    if note is not None:
        d["note"] = note
    d.pop("key", None)
    report(key, **d)


def read_all() -> list[dict]:
    """Every job's last report, in STAGES order, with a `label`; a stage that
    has not reported is `queued`."""
    seen = {}
    if BUILD_DIR.exists():
        for p in BUILD_DIR.glob("*.json"):
            try:
                d = json.loads(p.read_text())
                seen[d.get("key", p.stem)] = d
            except (OSError, ValueError):
                continue
    out = []
    for key, label in STAGES:
        d = seen.pop(key, None) or {"key": key, "state": "queued", "done": 0, "total": 0}
        out.append({**d, "label": label})
    for key in sorted(seen):
        out.append({**seen[key], "label": seen[key].get("label", key)})
    now = time.time()
    for d in out:
        # a job that stopped reporting without finishing is not running
        if d.get("state") == "running" and now - (d.get("updated") or now) > 900:
            d["state"] = "stalled"
    return out


def _fmt_eta(s) -> str:
    if s is None:
        return ""
    s = int(s)
    return f"{s // 3600}h {s % 3600 // 60:02d}m" if s >= 3600 else f"{s // 60}m {s % 60:02d}s"


def render_text(width: int = 34) -> str:
    lines = []
    for d in read_all():
        tot, done = d.get("total") or 0, d.get("done") or 0
        frac = min(done / tot, 1.0) if tot else (1.0 if d.get("state") == "done" else 0.0)
        bar = "█" * int(round(frac * width)) + "░" * (width - int(round(frac * width)))
        tail = {"done": "done", "queued": "queued", "stalled": "STALLED", "failed": "FAILED", "paused": "paused"}.get(
            d.get("state"), f"{_fmt_eta(d.get('eta_s'))} left")
        count = f"{done:,}/{tot:,} {d.get('unit', '')}".strip() if tot else ""
        lines.append(f"{d['label']}\n  {bar} {frac * 100:5.1f}%  {count}  {tail}"
                     + (f"  ({d['failed']} failed)" if d.get("failed") else "")
                     + (f"\n  {d['note']}" if d.get("note") else ""))
    return "\n".join(lines)


def main() -> int:
    import argparse
    ap = argparse.ArgumentParser(prog="csc2.progress")
    ap.add_argument("--serve", type=int, metavar="PORT",
                    help="serve progress.html and the job files on this port")
    ap.add_argument("--watch", action="store_true", help="redraw every 5 s")
    args = ap.parse_args()
    if args.serve:
        import functools
        import http.server
        import shutil
        BUILD_DIR.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(Path(__file__).with_name("progress.html"), BUILD_DIR / "index.html")

        class H(http.server.SimpleHTTPRequestHandler):
            def do_GET(self):
                if self.path.split("?")[0] == "/status.json":
                    body = json.dumps({"now": time.time(), "jobs": read_all()}).encode()
                    self.send_response(200)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Cache-Control", "no-store")
                    self.send_header("Content-Length", str(len(body)))
                    self.end_headers()
                    self.wfile.write(body)
                    return
                super().do_GET()

            def log_message(self, *a):
                pass

        srv = http.server.ThreadingHTTPServer(
            ("0.0.0.0", args.serve), functools.partial(H, directory=str(BUILD_DIR)))
        print(f"[csc2.progress] http://localhost:{args.serve}/", flush=True)
        srv.serve_forever()
        return 0
    while True:
        out = render_text()
        if args.watch:
            sys.stdout.write("\x1b[2J\x1b[H")
        print(out, flush=True)
        if not args.watch:
            return 0
        time.sleep(5)


if __name__ == "__main__":
    sys.exit(main())
