"""Tiny zero-dependency HTTP server for the live progress webpage.

Reads `dashboard/status.json` and scans `--runs-dir` (local `runs/` or a synced Google Drive
Colab runs folder) for live `run.json`, `metrics.jsonl`, and `.wav` samples every request.

Usage:
    uv run python scripts/dashboard.py
    uv run python scripts/dashboard.py --runs-dir "$HOME/Library/CloudStorage/.../hv-speech/runs"
"""

import argparse
import json
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import unquote

ROOT = Path(__file__).resolve().parent.parent
DASHBOARD = ROOT / "dashboard"


def scan_runs(runs_dir: Path) -> list[dict]:
    """Read live progress from every run directory containing run.json or metrics.jsonl."""
    if not runs_dir.is_dir():
        return []
    found = []
    for folder in sorted(p for p in runs_dir.iterdir() if p.is_dir()):
        run_file, metrics_file = folder / "run.json", folder / "metrics.jsonl"
        if not run_file.exists() and not metrics_file.exists():
            continue
        run = json.loads(run_file.read_text("utf-8")) if run_file.exists() else {}
        rows = []
        if metrics_file.exists():
            for line in metrics_file.read_text("utf-8").splitlines():
                if not line.strip():
                    continue
                try:
                    rows.append(json.loads(line))
                except json.JSONDecodeError:
                    pass  # tolerate an in-progress append from Colab/Drive sync
        last = rows[-1] if rows else {}
        sessions = run.get("sessions") or []
        session = sessions[-1] if sessions else {}
        total = run.get("config", {}).get("optim", {}).get("steps", 0)
        step = int(last.get("step", 0))
        first_step = int(session.get("first_step", 1))
        done_in_session = max(0, step - first_step + 1)
        sec = last.get("session_seconds")
        eta = (sec / done_in_session) * max(0, total - step) if sec and done_in_session else None
        samples = [
            {"name": wav.name, "url": f"/runs/{folder.name}/{wav.name}"}
            for wav in sorted(folder.glob("*.wav"))
        ]

        def _metric_loss(r: dict) -> float | None:
            for key in ("loss", "loss_mel", "loss_g"):
                val = r.get(key)
                if isinstance(val, int | float):
                    return float(val)
            return None

        found.append(
            {
                "name": folder.name,
                "step": step,
                "total_steps": total,
                "last_loss": _metric_loss(last),
                "device": session.get("device"),
                "device_name": session.get("device_name"),
                "precision": session.get("precision"),
                "category": run.get("category", "A"),
                "eta_seconds": eta,
                "history": [
                    {"step": r["step"], "loss": val}
                    for r in rows[-200:]
                    if (val := _metric_loss(r)) is not None
                ],
                "samples": samples,
            }
        )
    return found


def make_handler(runs_dir: Path):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args) -> None:
            return

        def _send(self, code: int, body: bytes, content_type: str) -> None:
            self.send_response(code)
            self.send_header("Content-Type", content_type)
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self) -> None:
            path = unquote(self.path.split("?", 1)[0])
            if path in ("/", "/index.html"):
                self._send(200, (DASHBOARD / "index.html").read_bytes(), "text/html; charset=utf-8")
            elif path == "/api/status":
                status = json.loads((DASHBOARD / "status.json").read_text("utf-8"))
                status["runs"] = scan_runs(runs_dir)
                self._send(200, json.dumps(status).encode("utf-8"), "application/json")
            elif path.startswith("/runs/") and path.endswith(".wav"):
                rel = Path(path.removeprefix("/runs/"))
                target = (runs_dir / rel).resolve()
                if target.is_file() and target.is_relative_to(runs_dir.resolve()):
                    self._send(200, target.read_bytes(), "audio/wav")
                else:
                    self._send(404, b"not found", "text/plain")
            else:
                self._send(404, b"not found", "text/plain")

    return Handler


def main() -> None:
    parser = argparse.ArgumentParser(description="Serve the live Dracarys TTS progress webpage")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--runs-dir", type=Path, default=ROOT / "runs")
    args = parser.parse_args()
    ThreadingHTTPServer.allow_reuse_address = True
    server = ThreadingHTTPServer(("127.0.0.1", args.port), make_handler(args.runs_dir))
    print(f"Live dashboard: http://127.0.0.1:{args.port} (watching {args.runs_dir})")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        server.server_close()


if __name__ == "__main__":
    main()
