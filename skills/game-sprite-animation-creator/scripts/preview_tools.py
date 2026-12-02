#!/usr/bin/env python3
"""No-cache local preview server, safe port picker, and silent headless Chrome screenshotter.

Always launches headless Chrome with `--mute-audio` and verifies screenshots are non-blank.

Subcommands:
  python3 preview_tools.py pick-port [--min 8766 --max 8899 --exclude 8765]
  python3 preview_tools.py serve --root /path/to/dir [--port 8766]
  python3 preview_tools.py screenshot --url http://127.0.0.1:8766/ --out shot.png
                                      [--width 1920 --height 1080 --wait-ms 3500]
"""
from __future__ import annotations

import argparse
import functools
import http.server
import os
import shutil
import socket
import socketserver
import subprocess
import sys
import tempfile
import urllib.error
import urllib.request
from pathlib import Path

from PIL import Image, ImageStat

CHROME_CANDIDATES = (
    "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome",
    "/Applications/Chromium.app/Contents/MacOS/Chromium",
    "google-chrome",
    "chromium",
    "chromium-browser",
)


def find_chrome() -> str:
    env_bin = os.environ.get("CHROME_BIN", "").strip()
    if env_bin and Path(env_bin).is_file():
        return env_bin
    for cand in CHROME_CANDIDATES:
        if cand.startswith("/") and Path(cand).is_file():
            return cand
        resolved = shutil.which(cand)
        if resolved:
            return resolved
    raise FileNotFoundError("Chrome/Chromium binary not found. Set CHROME_BIN or install Google Chrome.")


def is_port_free(port: int, excluded: set[int]) -> bool:
    if port in excluded:
        return False
    probe = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    try:
        if probe.connect_ex(("127.0.0.1", port)) == 0:
            return False
    finally:
        probe.close()
    srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    try:
        srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        srv.bind(("127.0.0.1", port))
        return True
    except OSError:
        return False
    finally:
        srv.close()


def cmd_pick_port(args: argparse.Namespace) -> int:
    excluded = {int(x.strip()) for x in args.exclude.split(",") if x.strip()}
    for port in range(args.min_port, args.max_port + 1):
        if is_port_free(port, excluded):
            print(port)
            return 0
    print(f"[FAIL] No free port in {args.min_port}..{args.max_port} (excluded {sorted(excluded)})", file=sys.stderr)
    return 1


class NoCacheHandler(http.server.SimpleHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def end_headers(self) -> None:
        self.send_header("Cache-Control", "no-store, must-revalidate")
        self.send_header("Expires", "0")
        super().end_headers()


class FastThreadingTCPServer(socketserver.ThreadingTCPServer):
    allow_reuse_address = True
    daemon_threads = True
    request_queue_size = 128


def cmd_serve(args: argparse.Namespace) -> int:
    root = args.root.expanduser().resolve()
    if not root.is_dir():
        print(f"[FAIL] Serve root does not exist: {root}", file=sys.stderr)
        return 1
    handler = functools.partial(NoCacheHandler, directory=str(root))
    with FastThreadingTCPServer(("127.0.0.1", args.port), handler) as httpd:
        print(f"Serving {root} (no-cache) on http://127.0.0.1:{args.port}/", flush=True)
        try:
            httpd.serve_forever()
        except KeyboardInterrupt:
            pass
    return 0


def verify_non_blank(path: Path) -> str:
    if not path.is_file() or path.stat().st_size == 0:
        raise RuntimeError(f"Screenshot missing or empty: {path}")
    with Image.open(path) as im:
        stat = ImageStat.Stat(im.convert("RGB"))
        max_sd = max(stat.stddev)
        if max_sd < 1.0:
            raise RuntimeError(f"Screenshot appears blank/solid (max stddev={max_sd:.2f}): {path}")
        return f"{im.width}x{im.height}, {path.stat().st_size // 1024}KB, stddev={max_sd:.1f}"


def cmd_screenshot(args: argparse.Namespace) -> int:
    try:
        chrome = find_chrome()
        with urllib.request.urlopen(urllib.request.Request(args.url, method="GET"), timeout=5) as resp:
            if resp.status >= 400:
                raise RuntimeError(f"HTTP {resp.status} for {args.url}")
    except (FileNotFoundError, urllib.error.URLError, RuntimeError) as exc:
        print(f"[FAIL] {exc}", file=sys.stderr)
        return 1

    out_path = args.out.expanduser().resolve()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_prof = Path(tempfile.mkdtemp(prefix="sprite_preview_chrome_"))
    try:
        cmd = [
            chrome,
            "--headless=new",
            "--mute-audio",
            "--disable-gpu",
            "--no-first-run",
            "--no-default-browser-check",
            "--hide-scrollbars",
            f"--user-data-dir={tmp_prof}",
            f"--window-size={args.width},{args.height}",
            f"--virtual-time-budget={args.wait_ms}",
            f"--screenshot={out_path}",
            args.url,
        ]
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=60)
        if proc.returncode != 0:
            tail = (proc.stderr or proc.stdout or "").strip()[-400:]
            print(f"[FAIL] Chrome exit={proc.returncode}: {tail}", file=sys.stderr)
            return 1
        info = verify_non_blank(out_path)
    finally:
        shutil.rmtree(tmp_prof, ignore_errors=True)
    print(f"[OK] Saved {out_path} ({info})")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description="No-cache preview server & silent screenshot helper")
    sub = ap.add_subparsers(dest="cmd", required=True)

    pp = sub.add_parser("pick-port", help="Find an available localhost port")
    pp.add_argument("--min", dest="min_port", type=int, default=8766)
    pp.add_argument("--max", dest="max_port", type=int, default=8899)
    pp.add_argument("--exclude", default="8765", help="Comma-separated reserved ports to never pick")

    sv = sub.add_parser("serve", help="Run a no-cache threaded HTTP server on 127.0.0.1")
    sv.add_argument("--root", type=Path, default=Path("."))
    sv.add_argument("--port", type=int, default=8766)

    sc = sub.add_parser("screenshot", help="Capture a muted headless Chrome screenshot")
    sc.add_argument("--url", required=True)
    sc.add_argument("--out", type=Path, required=True)
    sc.add_argument("--width", type=int, default=1920)
    sc.add_argument("--height", type=int, default=1080)
    sc.add_argument("--wait-ms", type=int, default=3500)

    args = ap.parse_args()
    if args.cmd == "pick-port":
        return cmd_pick_port(args)
    if args.cmd == "serve":
        return cmd_serve(args)
    return cmd_screenshot(args)


if __name__ == "__main__":
    sys.exit(main())
