# Google AI Studio macOS Chrome JXA Automation Guide

When generating dozens of image-to-video sprite clips through Google AI Studio's web UI, `scripts/ai_studio_video_runner.py` automates submission, polling, multi-endpoint quota rotation, and MP4 download without interrupting your foreground work.

---

## 1. One-Time macOS Chrome Setup

1. Open your normal **Google Chrome** GUI app and sign in to Google AI Studio (and any enterprise/preprod host you use).
2. In Chrome's menu bar, enable:
   **`View → Developer → Allow JavaScript from Apple Events`**
3. On macOS first run, grant your terminal/IDE **Automation** permission for `Google Chrome` and `System Events` if prompted.
4. If it is your **first** time uploading media in AI Studio, manually upload any single image once and acknowledge the `Start creating with media` dialog in the browser. (`ai_studio_video_runner.py` is **Fail-Closed** and intentionally refuses to auto-click compliance/privacy dialogs or bypass SSO re-auth!)

> **Why NOT a built-in sandboxed webview / headless Playwright browser?**
> Isolated webviews do not share your signed-in Chrome SSO cookies and frequently block local file uploads or trigger repeated login challenges.

---

## 2. Configuring Multi-Endpoint Quota Rotation

Create a gitignored `endpoints.local.json` (never commit private internal hostnames to public repos!):

```json
{
  "endpoints": [
    { "host": "aistudio.google.com", "model": "gemini-omni-1.2-flash" },
    { "host": "aistudio.google.com", "model": "gemini-omni-1.1-flash" }
  ]
}
```

If you have access to both a secondary/preprod host and a primary/prod host, list all **4 `(host, model)` pairs** in priority order (prefer `1.2-flash` for complex equestrian/multi-figure choreography; `1.1-flash` is fast and strong for gentle `ready` / `work` / walk loops!).

Alternatively pass via env var or repeated CLI flags:
```sh
export SPRITE_VIDEO_ENDPOINTS="aistudio.google.com:gemini-omni-1.2-flash,aistudio.google.com:gemini-omni-1.1-flash"
# or:
python3 scripts/ai_studio_video_runner.py --specs specs.json --out-dir videos/ \
  --endpoint aistudio.google.com:gemini-omni-1.2-flash \
  --endpoint aistudio.google.com:gemini-omni-1.1-flash
```

---

## 3. Engineering Defenses Built Into `ai_studio_video_runner.py`

| Chrome / AI Studio Quirk | How the Runner Handles It |
| :--- | :--- |
| Headless screenshot Chrome shares app name `"Google Chrome"` | Pins main GUI PID via `pgrep -f "MacOS/Google Chrome$"` and calls `Application(pid)`. |
| macOS AppleEvent intermittent `-1728` error | Passes JS via temporary UTF-8 file (`NSString.stringWithContentsOfFileEncodingError`) wrapped in a **3× retry loop** (1.2s backoff). |
| `mat-select` innerText includes subtitle/helper lines | Reads `.mat-mdc-select-value-text, .mat-select-value-text` and extracts **first line only** (`.split(/\r?\n/)[0].trim()`). |
| Angular Material ignores direct `input.value = ...` | Uses native prototype setter (`Object.getOwnPropertyDescriptor(HTMLInputElement.prototype, 'value').set`) + dispatches bubbling `input` & `change` events. |
| `Video Task` dropdown hidden initially | Checks if absent, clicks `button[aria-label="Expand or collapse advanced settings"]`, then selects `Image to Video`. |
| Permanent `[role=alert]` region banner | Filters out alerts containing `"Feature Availability"` so polling never mistakes info banners for failures. |
| Virtual scrolling skips mounting `<video>` in background tabs | Stays **100% in background** during generation; ONLY once finished, saves current `frontmost` app, briefly focuses the Chrome tab to scroll/mount `<video>`, pulls base64 via chunked `fetch(video.src)` (`900 KB` slices), and **restores your previous foreground app inside `finally`**. |
| Premature finish race (`stop=True` during brief focus) | Detects `stop=True`, restores foreground app immediately, and resumes background polling. |
| Interactive streaming models (`genie-4`) | Detects `/live` redirect and aborts cleanly instead of hanging. |
| Corrupted/partial download | Writes to `.mp4.tmp`, verifies via `cv2.VideoCapture` (`frames >= min_frames`, `w >= 640`, `h >= 360`, `size > 100 KB`), then atomically `os.replace`. |

---

## 4. Daily Quota Reset & Overnight Resume

- Daily quotas typically reset at **`00:00 PST`** (US Pacific midnight), yielding ~**40–45** short (4s) clips per cycle across endpoints.
- When all configured endpoints hit rate limits, the runner exits cleanly with **code `42`**.
- Re-running the exact same command skips every already-valid `.mp4` (`[SKIP]`) and resumes from the first remaining clip.
- If your agent platform provides a one-shot scheduler (e.g. Antigravity `schedule` tool), schedule a wakeup at `00:05 PST` to resume automatically!

---

## 5. Dual-Backend Fallback (Google Flow) & Other Video Backends

Everything downstream of `videos/*.mp4` is **100% vendor-agnostic**:
- **Primary → Secondary Fallback (AI Studio → Google Flow)**: Run zero-cost AI Studio multi-endpoint rotation first (`exit 42` when daily quotas exhaust). For urgent large batches (e.g., 100+ combat transition strips), obtain explicit user approval before switching remaining clips to **Google Flow** (`Omni 1.2 Flash`, `720p x1`), binding exact lossless first & last keyframe PNG plates and enforcing a credit-usage guard per batch.
- **Other Backends (Veo API, Runway, Kling, Wan, ComfyUI)**: Export `1280×720` (16:9) MP4s (`H.264`, 24–30 fps) with `first = last = plate.png` (loops) or `first = A.png, last = B.png` (transitions/morphs), place them in `work/videos/<uid>_<clip>.mp4`, and run `extract_video_qc.py` → `video_to_strips.py` → `qa_sprite_loops.py` identically.
