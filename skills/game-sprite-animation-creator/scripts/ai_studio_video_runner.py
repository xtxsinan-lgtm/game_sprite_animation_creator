#!/usr/bin/env python3
"""Resumable, background-polite Google AI Studio video batch runner via macOS Chrome JXA.

Supports BOTH single-plate loop clips (same plate uploaded as first & last frame) AND
dual-keyframe state-morph transitions (distinct plate A & plate B).

Key production guardrails built in:
  1. Main Chrome PID pinning (`pgrep -f "MacOS/Google Chrome$"`) — never grabs headless Chrome.
  2. Tab ID caching + temp `.js` file + 3x AppleEvent `-1728` retry protection.
  3. Clean Angular Material automation (`mat-select` first-line read, native value setter + events).
  4. High-quality JPEG (`quality=96, subsampling=0`) `DataTransfer` dual-file injection.
  5. Fail-Closed compliance & SSO guard: immediately stops on `mat-dialog-container` or login
     redirects (max 2 consecutive submit failures) — NEVER bypasses auth or auto-clicks dialogs.
  6. Background-polite waiting: NEVER raises Chrome while generating; filters out permanent
     `"Feature Availability"` `[role=alert]` banner; briefly records/restores `frontmost` app
     in `finally` only to mount virtual-scrolled `<video>` DOM and stream base64 chunks.
  7. Recovers cleanly from `"Still generating"` (`stop=True`) race condition.
  8. Multi-endpoint daily-quota rotation (`--endpoints`, `--endpoint host:model`, or env
     `SPRITE_VIDEO_ENDPOINTS`). Exits with code `42` when all endpoints exhaust quota.
  9. Atomic `.tmp` -> `os.replace` MP4 write after `cv2.VideoCapture` decode verification,
     plus `manifest.json` + `quota_log.jsonl` telemetry and 100% idempotent `[SKIP]` resume.

NOTE: Real-time world stream models (e.g. `genie-4`, which redirects to `/live`) are NOT suitable
for offline MP4 sprite slicing. Use image-to-video models (e.g. `gemini-omni-1.2-flash`,
`gemini-omni-1.1-flash`).

Usage:
  python3 ai_studio_video_runner.py --specs specs.json --out-dir work/videos/
      [--endpoints endpoints.local.json] [--endpoint aistudio.google.com:gemini-omni-1.2-flash]
      [--only id1,id2] [--max-jobs 0] [--delay 10] [--min-frames 40] [--force]
      [--post-hook "python3 extract_video_qc.py ..."] [--dry-run]
"""
from __future__ import annotations

import argparse
import base64
import io
import json
import os
import shlex
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

from PIL import Image

from _common import load_json, save_json_atomic, validate_video
from prompt_linter import iter_normalized_jobs

DEFAULT_ENDPOINTS: list[tuple[str, str]] = [
    ("aistudio.google.com", "gemini-omni-1.2-flash"),
    ("aistudio.google.com", "gemini-omni-1.1-flash"),
]

AUTH_REDIRECT_MARKERS = ("accounts.google.com", "login.corp.", "/signin", "/ServiceLogin")
RATE_LIMIT_MARKERS = ("rate limit", "quota", "too many requests", "429", "resource exhausted")
PERMANENT_ALERT_IGNORE = ("feature availability",)


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def append_jsonl(path: Path, event: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    row = {"ts": time.strftime("%Y-%m-%d %H:%M:%S"), "epoch": int(time.time()), **event}
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")


def parse_endpoints(endpoints_file: Path | None, cli_endpoints: list[str]) -> list[tuple[str, str]]:
    """Resolve prioritized (host, model) list from CLI > JSON file > env var > default."""
    if cli_endpoints:
        out = []
        for item in cli_endpoints:
            if ":" not in item:
                raise ValueError(f"Expected --endpoint 'host:model', got {item!r}")
            h, m = item.split(":", 1)
            out.append((h.strip(), m.strip()))
        return out
    if endpoints_file is not None:
        raw = load_json(endpoints_file)
        items = raw["endpoints"] if isinstance(raw, dict) and "endpoints" in raw else raw
        if not isinstance(items, list) or not items:
            raise ValueError(f"Empty or invalid endpoints list in {endpoints_file}")
        return [(str(e["host"]).strip(), str(e["model"]).strip()) for e in items]
    env_val = os.environ.get("SPRITE_VIDEO_ENDPOINTS", "").strip()
    if env_val:
        out = []
        for tok in env_val.split(","):
            tok = tok.strip()
            if not tok:
                continue
            if ":" not in tok:
                raise ValueError(f"Invalid SPRITE_VIDEO_ENDPOINTS entry {tok!r}; use 'host:model'")
            h, m = tok.split(":", 1)
            out.append((h.strip(), m.strip()))
        if out:
            return out
    return list(DEFAULT_ENDPOINTS)


def is_rate_limit(msg: str) -> bool:
    low = msg.lower()
    return any(w in low for w in RATE_LIMIT_MARKERS)


def is_auth_redirect(url: str) -> bool:
    low = url.lower()
    return any(m in low for m in AUTH_REDIRECT_MARKERS)


def main_chrome_pid() -> int:
    """Pin the user's primary macOS Google Chrome GUI process (ignoring headless instances)."""
    if sys.platform != "darwin":
        raise RuntimeError("Chrome JXA automation requires macOS (`osascript`).")
    res = subprocess.run(["pgrep", "-f", "MacOS/Google Chrome$"], capture_output=True, text=True)
    pids = [ln.strip() for ln in res.stdout.splitlines() if ln.strip()]
    if not pids:
        raise RuntimeError("Main Google Chrome process not found. Open Chrome and sign in to AI Studio first.")
    return int(pids[0])


def run_jxa(code: str, *args: Any, timeout: int = 35) -> str:
    r = subprocess.run(
        ["osascript", "-l", "JavaScript", "-", *[str(a) for a in args]],
        input=code,
        capture_output=True,
        text=True,
        timeout=timeout,
    )
    if r.returncode != 0:
        raise RuntimeError(f"JXA error: {r.stderr.strip()[:240]}")
    return r.stdout.rstrip("\r\n")


def exec_js(pid: int, tid: str, js: str, timeout: int = 35, retries: int = 3) -> str:
    """Execute JS inside pinned Chrome tab with temp-file transport & AppleEvent -1728 retries."""
    with tempfile.NamedTemporaryFile("w", suffix=".js", delete=False, encoding="utf-8") as tf:
        tf.write(js)
        js_path = tf.name
    jxa_code = """
ObjC.import("Foundation");
function run(argv) {
  const chrome = Application(parseInt(argv[0], 10));
  const tid = String(argv[1]);
  const js = ObjC.unwrap($.NSString.stringWithContentsOfFileEncodingError(argv[2], $.NSUTF8StringEncoding, null));
  for (const w of chrome.windows()) {
    for (const t of w.tabs()) {
      if (String(t.id()) === tid) {
        const res = t.execute({javascript: js});
        return res === undefined || res === null ? "" : String(res);
      }
    }
  }
  return "__TAB_NOT_FOUND__";
}
"""
    try:
        last_err: Exception | None = None
        for _ in range(retries):
            try:
                out = run_jxa(jxa_code, pid, tid, js_path, timeout=timeout)
                if out == "__TAB_NOT_FOUND__":
                    raise RuntimeError(f"Chrome tab id={tid} no longer exists")
                return out
            except Exception as exc:
                last_err = exc
                time.sleep(1.2)
        assert last_err is not None
        raise last_err
    finally:
        try:
            os.unlink(js_path)
        except OSError:
            pass


def find_studio_tab(pid: int, hosts: list[str], cache_file: Path) -> str:
    saved = cache_file.read_text(encoding="utf-8").strip() if cache_file.is_file() else ""
    hosts_json = json.dumps(sorted(set(hosts)))
    res = run_jxa(f"""
function run(argv) {{
  const chrome = Application(parseInt(argv[0], 10));
  const saved = String(argv[1]);
  const hosts = {hosts_json};
  let fallback = "";
  for (const w of chrome.windows()) {{
    for (const t of w.tabs()) {{
      const id = String(t.id());
      const url = String(t.url() || "");
      if (saved && id === saved) return id;
      if (hosts.some(h => url.includes(h)) || url.includes("aistudio")) fallback = id;
    }}
  }}
  return fallback;
}}
""", pid, saved)
    if not res:
        raise RuntimeError(
            f"No AI Studio tab found in main Chrome matching {hosts}. "
            "Open an AI Studio tab, sign in, enable 'View -> Developer -> Allow JavaScript from Apple Events', and retry."
        )
    cache_file.parent.mkdir(parents=True, exist_ok=True)
    cache_file.write_text(res + "\n", encoding="utf-8")
    return res


def get_front_app() -> str:
    r = subprocess.run(
        ["osascript", "-e", 'tell application "System Events" to get name of first process whose frontmost is true'],
        capture_output=True,
        text=True,
    )
    return r.stdout.strip()


def restore_app(name: str) -> None:
    if name and name != "Google Chrome":
        safe = name.replace("\\", "\\\\").replace('"', '\\"')
        subprocess.run(["osascript", "-e", f'tell application "{safe}" to activate'], capture_output=True)


def focus_tab(pid: int, tid: str, activate_chrome: bool = True) -> None:
    run_jxa("""
function run(argv) {
  const chrome = Application(parseInt(argv[0], 10));
  const tid = String(argv[1]);
  const act = argv[2] === "1";
  for (const w of chrome.windows()) {
    const tabs = w.tabs();
    for (let i = 0; i < tabs.length; i++) {
      if (String(tabs[i].id()) === tid) {
        w.activeTabIndex = i + 1;
        if (act) { w.index = 1; chrome.activate(); }
        return "ok";
      }
    }
  }
  return "miss";
}
""", pid, tid, "1" if activate_chrome else "0")


def wait_for_fresh_chat(pid: int, tid: str, model: str, timeout: int = 35) -> tuple[bool, str]:
    t0 = time.time()
    while time.time() - t0 < timeout:
        try:
            r = exec_js(pid, tid, f"""(() => {{
              const rs = document.querySelector('ms-run-settings');
              const ta = document.querySelector('textarea');
              const fi = document.querySelector('input[type=file]');
              const sel = [...document.querySelectorAll('ms-run-settings mat-select')].length;
              return JSON.stringify({{
                url: location.href,
                ok: !!(rs && ta && fi && sel >= 2),
                dlg: document.querySelectorAll('mat-dialog-container').length,
                modelOk: (rs ? rs.innerText : '').includes({json.dumps(model)}),
                turns: document.querySelectorAll('ms-chat-turn').length
              }});
            }})()""")
            d = json.loads(r)
            if is_auth_redirect(d.get("url", "")):
                return (False, f"SSO/login redirect: {d['url'][:100]}")
            if "/live" in d.get("url", ""):
                return (False, f"model redirected to /live interactive stream ({model} unsupported for MP4)")
            if d.get("dlg", 0) > 0:
                return (False, "modal dialog displayed (requires manual user acknowledgment)")
            if d.get("ok") and d.get("modelOk") and d.get("turns") == 0:
                return (True, "ready")
        except Exception:
            pass
        time.sleep(1.5)
    return (False, f"timed out loading fresh {model} chat")


def encode_plate_jpeg_b64(path: Path) -> str:
    buf = io.BytesIO()
    with Image.open(path) as im:
        im.convert("RGB").save(buf, format="JPEG", quality=96, subsampling=0)
    return base64.b64encode(buf.getvalue()).decode("ascii")


def submit_job(
    pid: int,
    tid: str,
    *,
    job_id: str,
    first_path: Path,
    last_path: Path,
    duration: int,
    prompt: str,
    host: str,
    model: str,
    aspect: str = "16:9",
    resolution: str = "720p",
) -> tuple[bool, str]:
    dur_s = str(int(duration))
    url = f"https://{host}/prompts/new_chat?model={model}"
    exec_js(pid, tid, f"location.href = {json.dumps(url)}; 'nav'")
    time.sleep(3.5)
    ok_chat, chat_msg = wait_for_fresh_chat(pid, tid, model, timeout=35)
    if not ok_chat:
        return (False, chat_msg)

    def select_mat(label: str, option: str) -> bool:
        a = exec_js(pid, tid, f"""(() => {{
          const s = [...document.querySelectorAll('mat-select')].find(e => (e.getAttribute('aria-label')||'') === {json.dumps(label)});
          if (!s) return 'NO_SEL';
          const vt = s.querySelector('.mat-mdc-select-value-text, .mat-select-value-text');
          const cur = (vt ? vt.innerText : s.innerText || '').trim().split(/\\r?\\n/)[0].trim();
          if (cur === {json.dumps(option)}) return 'ALREADY';
          s.click();
          return 'OPEN';
        }})()""")
        if a == "ALREADY":
            return True
        if a != "OPEN":
            return False
        time.sleep(0.6)
        b = exec_js(pid, tid, f"""(() => {{
          const o = [...document.querySelectorAll('mat-option')].find(e => (e.innerText||'').trim() === {json.dumps(option)});
          if (!o) return 'NO_OPT';
          o.click();
          return 'OK';
        }})()""")
        time.sleep(0.5)
        return b == "OK"

    if not select_mat("Aspect ratio", aspect) or not select_mat("Video Resolution", resolution):
        return (False, f"failed selecting {aspect} / {resolution}")

    exec_js(pid, tid, f"""(() => {{
      const setter = Object.getOwnPropertyDescriptor(HTMLInputElement.prototype, 'value').set;
      for (const inp of document.querySelectorAll('input[aria-label="Video duration in seconds"]')) {{
        setter.call(inp, {json.dumps(dur_s)});
        inp.dispatchEvent(new Event('input', {{bubbles: true}}));
        inp.dispatchEvent(new Event('change', {{bubbles: true}}));
      }}
      return 'ok';
    }})()""")
    time.sleep(0.4)

    exec_js(pid, tid, """(() => {
      if ([...document.querySelectorAll('mat-select')].some(e => e.getAttribute('aria-label') === 'Video Task')) return 'already';
      const btn = document.querySelector('button[aria-label="Expand or collapse advanced settings"]');
      if (btn) btn.click();
      return 'toggled';
    })()""")
    time.sleep(0.8)
    if not select_mat("Video Task", "Image to Video"):
        return (False, "failed selecting Video Task = Image to Video")

    # Verify settings applied before uploading files
    st = json.loads(exec_js(pid, tid, """(() => JSON.stringify({
      sel: Object.fromEntries([...document.querySelectorAll('ms-run-settings mat-select')].map(e => {
        const vt = e.querySelector('.mat-mdc-select-value-text, .mat-select-value-text');
        const firstLine = (vt ? vt.innerText : e.innerText || '').trim().split(/\\r?\\n/)[0].trim();
        return [e.getAttribute('aria-label'), firstLine];
      })),
      dur: [...document.querySelectorAll('input[aria-label="Video duration in seconds"]')].map(i => i.value)
    }))()"""))
    if (
        st["sel"].get("Aspect ratio") != aspect
        or st["sel"].get("Video Resolution") != resolution
        or st["sel"].get("Video Task") != "Image to Video"
        or dur_s not in st["dur"]
    ):
        return (False, f"settings mismatch: {st}")

    b1 = encode_plate_jpeg_b64(first_path)
    b2 = b1 if last_path.resolve() == first_path.resolve() else encode_plate_jpeg_b64(last_path)
    tag = job_id.replace(":", "_").replace("/", "_")
    exec_js(pid, tid, f"""(() => {{
      function toU8(b64) {{
        const bin = atob(b64);
        const u8 = new Uint8Array(bin.length);
        for (let i = 0; i < bin.length; i++) u8[i] = bin.charCodeAt(i);
        return u8;
      }}
      const inp = document.querySelector('input[type=file].file-input') || document.querySelector('input[type=file]');
      if (!inp) return 'NO_INPUT';
      const dt = new DataTransfer();
      dt.items.add(new File([toU8({json.dumps(b1)})], {json.dumps(tag + '_first.jpg')}, {{type: 'image/jpeg'}}));
      dt.items.add(new File([toU8({json.dumps(b2)})], {json.dumps(tag + '_last.jpg')}, {{type: 'image/jpeg'}}));
      inp.files = dt.files;
      inp.dispatchEvent(new Event('change', {{bubbles: true}}));
      return 'files=' + inp.files.length;
    }})()""")

    attached = False
    for _ in range(12):
        att = json.loads(exec_js(pid, tid, """(() => JSON.stringify({
          dlg: document.querySelectorAll('mat-dialog-container').length,
          n: [...document.querySelectorAll('img')].filter(i => (i.src||'').startsWith('data:image')).length
        }))()"""))
        if att["dlg"] > 0:
            return (False, "unexpected compliance/media modal dialog — please acknowledge manually in Chrome")
        if att["n"] >= 2:
            attached = True
            break
        time.sleep(1.0)
    if not attached:
        return (False, "first/last plate images did not attach")

    p_len = exec_js(pid, tid, f"""(() => {{
      const ta = document.querySelector('textarea[aria-label="Enter a prompt"]') || document.querySelector('textarea');
      if (!ta) return 'NO_TA';
      const setter = Object.getOwnPropertyDescriptor(HTMLTextAreaElement.prototype, 'value').set;
      ta.focus();
      setter.call(ta, {json.dumps(prompt)});
      ta.dispatchEvent(new Event('input', {{bubbles: true}}));
      ta.dispatchEvent(new Event('change', {{bubbles: true}}));
      return String(ta.value.length);
    }})()""")
    if p_len != str(len(prompt)):
        return (False, f"prompt injection length mismatch ({p_len} != {len(prompt)})")
    time.sleep(0.7)

    clk = exec_js(pid, tid, """(() => {
      const b = [...document.querySelectorAll('button')].find(e => /^Run/.test((e.getAttribute('aria-label')||e.innerText||'').trim()));
      if (!b) return 'NO_RUN';
      if (b.disabled || b.getAttribute('aria-disabled') === 'true') return 'DISABLED';
      b.click();
      return 'CLICKED';
    })()""")
    if clk != "CLICKED":
        return (False, f"Run click failed: {clk}")
    return (True, "submitted")


def poll_tab(pid: int, tid: str) -> dict[str, Any]:
    r = exec_js(pid, tid, """(() => {
      const txt = e => (e ? (e.innerText || e.textContent || '').trim().replace(/\\s+/g, ' ') : '');
      const turns = document.querySelectorAll('ms-chat-turn');
      const btns = [...document.querySelectorAll('button')];
      const stopBtn = btns.some(b => /^(Stop|Cancel)/.test((b.getAttribute('aria-label')||txt(b)||'').trim()));
      const runBtn = btns.find(b => /^Run/.test((b.getAttribute('aria-label')||txt(b)||'').trim()));
      const runText = runBtn ? txt(runBtn) : '';
      const spinner = !!document.querySelector('mat-spinner, mat-progress-spinner, [class*=running-indicator], .stop-button');
      const errs = [...document.querySelectorAll('mat-snack-bar-container, [role=alert], .error-message, .model-error, ms-error-chunk')]
        .map(txt).filter(s => s && !/^Run/.test(s)).slice(0, 4);
      const lastTxt = turns.length ? txt(turns[turns.length - 1]).slice(0, 220) : '';
      return JSON.stringify({
        url: location.href,
        turns: turns.length,
        stop: stopBtn || spinner || /Stop/i.test(runText),
        hasRun: !!runBtn,
        videos: document.querySelectorAll('video').length,
        hasThumbs: /thumb_up/.test(lastTxt),
        errs,
        lastTxt
      });
    })()""")
    return json.loads(r)


def filter_real_alerts(errs: list[str]) -> list[str]:
    return [e for e in errs if not any(ign in e.lower() for ign in PERMANENT_ALERT_IGNORE)]


def grab_video(pid: int, tid: str, out_mp4: Path, *, min_frames: int = 40, max_wait: int = 16) -> tuple[bool, str]:
    vinfo: dict[str, Any] = {}
    for _ in range(max_wait):
        exec_js(pid, tid, """(() => {
          const ts = [...document.querySelectorAll('ms-chat-turn')];
          if (ts.length) ts[ts.length - 1].scrollIntoView({block: 'end'});
          return 'ok';
        })()""")
        vinfo = json.loads(exec_js(pid, tid, """(() => {
          const txt = e => (e ? (e.innerText||'').trim().replace(/\\s+/g,' ') : '');
          const v = [...document.querySelectorAll('video')].pop();
          const errs = [...document.querySelectorAll('mat-snack-bar-container, [role=alert], .model-error, .error-message, ms-error-chunk')].map(txt).filter(Boolean);
          const stop = [...document.querySelectorAll('button')].some(b => /^(Stop|Cancel)/.test((b.getAttribute('aria-label')||txt(b)||'').trim()));
          return JSON.stringify({n: document.querySelectorAll('video').length, src: v ? (v.currentSrc||v.src||'') : '', stop, errs});
        })()"""))
        real_e = filter_real_alerts(vinfo.get("errs") or [])
        if real_e and any(w in " ".join(real_e).lower() for w in ("rate limit", "quota", "blocked", "policy", "failed", "error")):
            return (False, f"err={' | '.join(real_e)[:180]}")
        if vinfo.get("n", 0) > 0 and vinfo.get("src"):
            break
        time.sleep(1.0)
    else:
        return (False, f"no video mounted (stop={vinfo.get('stop')})")

    exec_js(pid, tid, """(() => {
      const v = [...document.querySelectorAll('video')].pop();
      window.__vid = null; window.__vidErr = null;
      fetch(v.currentSrc || v.src).then(r => r.blob()).then(b => {
        const fr = new FileReader();
        fr.onload = () => { window.__vid = fr.result.split(',')[1]; };
        fr.onerror = () => { window.__vidErr = 'FileReader error'; };
        fr.readAsDataURL(b);
      }).catch(e => { window.__vidErr = String(e); });
      return 'started';
    })()""")

    nchars = 0
    for _ in range(30):
        st = exec_js(pid, tid, "(() => window.__vidErr ? 'ERR:' + window.__vidErr : (window.__vid ? 'LEN:' + window.__vid.length : 'WAIT'))()")
        if st.startswith("ERR:"):
            return (False, st)
        if st.startswith("LEN:"):
            nchars = int(st[4:])
            break
        time.sleep(0.5)
    if nchars < 100_000:
        return (False, f"short video blob ({nchars} b64 chars)")

    chunks = []
    step = 900_000
    for off in range(0, nchars, step):
        chunks.append(exec_js(pid, tid, f"(() => window.__vid.slice({off}, {off + step}))()", timeout=35))
    exec_js(pid, tid, "(() => { window.__vid = null; return 'freed'; })()")

    raw = base64.b64decode("".join(chunks))
    out_mp4.parent.mkdir(parents=True, exist_ok=True)
    tmp = out_mp4.with_suffix(".mp4.tmp")
    tmp.write_bytes(raw)
    ok, nf, vw, vh = validate_video(tmp, min_frames=min_frames)
    if not ok:
        try:
            tmp.unlink()
        except OSError:
            pass
        return (False, f"invalid decoded MP4 ({nf}f {vw}x{vh})")
    os.replace(tmp, out_mp4)
    return (True, f"{nf}f {vw}x{vh} {len(raw) // 1024}KB")


def wait_and_download(pid: int, tid: str, out_mp4: Path, *, timeout: int = 240, min_frames: int = 40) -> tuple[str, str]:
    t0 = time.time()
    seen_running = False
    while time.time() - t0 < timeout:
        time.sleep(4.5)
        try:
            st = poll_tab(pid, tid)
        except Exception as exc:
            log(f"  poll retry: {exc}")
            continue
        if is_auth_redirect(st.get("url", "")):
            return ("auth", f"redirected to {st['url'][:100]}")
        real_errs = filter_real_alerts(st.get("errs") or [])
        combined = " | ".join(real_errs) + " " + (st.get("lastTxt") or "")
        if is_rate_limit(combined):
            return ("rate_limit", combined[:160])
        if st.get("stop"):
            seen_running = True
            continue
        ready = st.get("videos", 0) > 0 or st.get("hasThumbs") or (seen_running and st.get("turns", 0) >= 2)
        if ready:
            prev_app = get_front_app()
            try:
                focus_tab(pid, tid, activate_chrome=True)
                time.sleep(1.5)
                ok_dl, detail = grab_video(pid, tid, out_mp4, min_frames=min_frames, max_wait=16)
            finally:
                restore_app(prev_app)
            if ok_dl:
                return ("ok", detail)
            if "stop=True" in detail:
                seen_running = True
                log("  still generating after brief tab check; returning to background poll...")
                continue
            if is_rate_limit(detail):
                return ("rate_limit", detail[:160])
            return ("dl_err", detail)
        if real_errs and (time.time() - t0 > 15.0):
            return ("err", " | ".join(real_errs)[:160])
    return ("timeout", f"elapsed {int(time.time() - t0)}s")


def main() -> int:
    ap = argparse.ArgumentParser(description="Resumable macOS Chrome JXA AI Studio video batch runner")
    ap.add_argument("--specs", type=Path, required=True, help="Specs JSON (flat `jobs` or nested `state_machine`)")
    ap.add_argument("--out-dir", type=Path, required=True, help="Directory to save downloaded .mp4 files")
    ap.add_argument("--base-dir", type=Path, default=None, help="Base dir for resolving relative plate paths")
    ap.add_argument("--endpoints", type=Path, default=None, help="JSON file listing prioritized {host, model} endpoints")
    ap.add_argument("--endpoint", action="append", default=[], help="Explicit host:model endpoint (repeatable)")
    ap.add_argument("--only", default="", help="Comma-separated subset of job IDs")
    ap.add_argument("--max-jobs", type=int, default=0, help="Stop after N newly generated videos (0=all)")
    ap.add_argument("--delay", type=int, default=10, help="Polite pause seconds between successful videos")
    ap.add_argument("--poll-timeout", type=int, default=240, help="Max wait seconds per video")
    ap.add_argument("--min-frames", type=int, default=40, help="Min decoded frames to accept an MP4")
    ap.add_argument("--aspect", default="16:9")
    ap.add_argument("--resolution", default="720p")
    ap.add_argument("--force", action="store_true", help="Regenerate even if valid MP4 already exists")
    ap.add_argument("--post-hook", default="", help="Optional shell command run after each video ({id} and {mp4} substituted)")
    ap.add_argument("--dry-run", action="store_true", help="Validate queue, plates & endpoints without touching Chrome")
    args = ap.parse_args()

    endpoints = parse_endpoints(args.endpoints, args.endpoint)
    data = load_json(args.specs)
    jobs = iter_normalized_jobs(data)
    base_dir = args.base_dir or args.specs.resolve().parent
    only = {s.strip() for s in args.only.split(",") if s.strip()} or None
    if only:
        jobs = [j for j in jobs if j["id"] in only]

    args.out_dir.mkdir(parents=True, exist_ok=True)
    meta_root = args.out_dir.parent
    manifest_p = meta_root / "manifest.json"
    quota_log_p = meta_root / "quota_log.jsonl"
    tab_cache_p = meta_root / ".chrome_tab_id"
    manifest = load_json(manifest_p) if manifest_p.is_file() else {}

    todo = []
    skipped = 0
    for j in jobs:
        fname = j["id"].replace(":", "_").replace("/", "_") + ".mp4"
        mp4 = args.out_dir / fname
        ok, nf, vw, vh = validate_video(mp4, min_frames=args.min_frames)
        if ok and not args.force:
            skipped += 1
            continue
        p1 = Path(j["first"]) if Path(j["first"]).is_absolute() else (base_dir / j["first"])
        p2 = Path(j["last"]) if Path(j["last"]).is_absolute() else (base_dir / j["last"])
        if not p1.is_file() or not p2.is_file():
            raise FileNotFoundError(f"Job {j['id']}: missing plate(s) first={p1} last={p2}")
        todo.append((j, mp4, p1, p2))

    log(f"Queue: total={len(jobs)} existing={skipped} todo={len(todo)} endpoints={endpoints}")
    if args.dry_run:
        for j, mp4, p1, p2 in todo:
            kind = "loop" if p1.resolve() == p2.resolve() else "morph"
            print(f"  [PLAN] {j['id']} ({kind}, {j['duration']}s) -> {mp4.name}")
        return 0
    if not todo:
        log("ALL_DONE")
        return 0

    pid = main_chrome_pid()
    tid = find_studio_tab(pid, [h for h, _ in endpoints], tab_cache_p)
    eidx = 0
    generated = 0
    submit_fails = 0

    for j, mp4, p1, p2 in todo:
        if args.max_jobs > 0 and generated >= args.max_jobs:
            log(f"Reached --max-jobs={args.max_jobs}; stopping cleanly.")
            break
        done = False
        while eidx < len(endpoints) and not done:
            host, model = endpoints[eidx]
            log(f"--- [{skipped + generated + 1}/{len(jobs)}] {j['id']} via {host} / {model} ({j['duration']}s) ---")
            t_start = time.time()
            ok_s, msg_s = submit_job(
                pid, tid, job_id=j["id"], first_path=p1, last_path=p2,
                duration=int(j["duration"]), prompt=j["prompt"],
                host=host, model=model, aspect=args.aspect, resolution=args.resolution,
            )
            if not ok_s:
                submit_fails += 1
                log(f"  [SUBMIT_FAIL {submit_fails}/2] {msg_s}")
                append_jsonl(quota_log_p, {"host": host, "model": model, "job": j["id"], "status": "submit_fail", "msg": msg_s[:160]})
                if submit_fails >= 2 or "SSO" in msg_s or "modal" in msg_s:
                    log("[STOP] Fail-closed abort (manual Chrome sign-in or dialog acknowledgment required).")
                    return 2
                time.sleep(3.0)
                continue
            submit_fails = 0
            status, detail = wait_and_download(pid, tid, mp4, timeout=args.poll_timeout, min_frames=args.min_frames)
            elapsed = round(time.time() - t_start, 1)
            if status == "auth":
                log(f"[STOP] Auth redirect detected: {detail}")
                return 2
            if status == "rate_limit":
                log(f"  [QUOTA] {host}/{model} exhausted ({detail}); rotating to next endpoint")
                append_jsonl(quota_log_p, {"host": host, "model": model, "job": j["id"], "status": "rate_limit", "msg": detail[:160]})
                eidx += 1
                continue
            if status != "ok":
                log(f"  [ERR] status={status} detail={detail}")
                append_jsonl(quota_log_p, {"host": host, "model": model, "job": j["id"], "status": status, "msg": detail[:160]})
                break
            generated += 1
            done = True
            log(f"  [OK] Saved {mp4.name} ({elapsed}s) -> {detail}")
            manifest[j["id"]] = {
                "elapsed_s": elapsed,
                "file": mp4.name,
                "host": host,
                "id": j["id"],
                "info": detail,
                "model": model,
                "ts": time.strftime("%Y-%m-%d %H:%M:%S"),
            }
            save_json_atomic(manifest_p, manifest)
            append_jsonl(quota_log_p, {"host": host, "model": model, "job": j["id"], "status": "ok", "elapsed_s": elapsed, "info": detail})
            if args.post_hook:
                cmd = shlex.split(args.post_hook.replace("{id}", j["id"]).replace("{mp4}", str(mp4)))
                subprocess.run(cmd, check=False)
            if args.delay > 0 and (args.max_jobs == 0 or generated < args.max_jobs):
                time.sleep(args.delay)

        if eidx >= len(endpoints):
            log(f"[STOP] All {len(endpoints)} endpoint(s) exhausted daily quota ({skipped + generated}/{len(jobs)} complete).")
            return 42

    log(f"=== DONE generated={generated} total={skipped + generated}/{len(jobs)} ===")
    return 0


if __name__ == "__main__":
    sys.exit(main())
