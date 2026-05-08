import queue
import socket
import threading
import time
from collections import deque
from datetime import datetime
from http.server import BaseHTTPRequestHandler, HTTPServer

import cv2
import numpy as np
import streamlit as st
import torch

# ─── Page config ─────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="People Counter",
    page_icon="👁️",
    layout="wide",
    initial_sidebar_state="collapsed",
)

# ─── CSS ─────────────────────────────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=JetBrains+Mono:wght@300;400;700&family=Space+Grotesk:wght@300;500;700&display=swap');

html, body, [data-testid="stAppViewContainer"] {
    background: #080c10 !important;
    color: #e0eaf5 !important;
    font-family: 'Space Grotesk', sans-serif;
}
[data-testid="stHeader"] { background: transparent !important; }
.block-container { padding: 1.5rem 2rem 2rem !important; max-width: 1400px !important; }

[data-testid="stAppViewContainer"]::before {
    content: "";
    position: fixed; inset: 0; z-index: 9999;
    background: repeating-linear-gradient(
        0deg, transparent, transparent 2px,
        rgba(0,255,180,.015) 2px, rgba(0,255,180,.015) 4px
    );
    pointer-events: none;
}
.dash-title {
    font-family: 'JetBrains Mono', monospace;
    font-size: 1.1rem; font-weight: 300;
    letter-spacing: .35em; text-transform: uppercase;
    color: #00ffb4; margin-bottom: .1rem;
}
.dash-subtitle {
    font-size: .75rem; letter-spacing: .15em;
    color: #3a5c70; text-transform: uppercase; margin-bottom: 1.5rem;
}
.stat-card {
    background: linear-gradient(135deg,#0d1a24,#0a1520);
    border: 1px solid #0e2535; border-left: 3px solid #00ffb4;
    border-radius: 8px; padding: .9rem 1.1rem;
    margin-bottom: .6rem; position: relative; overflow: hidden;
}
.stat-card::after {
    content:""; position:absolute; top:0; right:0; width:60px; height:60px;
    background:radial-gradient(circle at top right,rgba(0,255,180,.07),transparent);
}
.stat-label {
    font-family:'JetBrains Mono',monospace;
    font-size:.6rem; letter-spacing:.25em; color:#3a7a6a;
    text-transform:uppercase; margin-bottom:.3rem;
}
.stat-value { font-family:'JetBrains Mono',monospace; font-size:2.2rem; font-weight:700; color:#00ffb4; line-height:1; }
.stat-unit  { font-size:.7rem; color:#3a7a6a; margin-left:.3rem; vertical-align:middle; }
.stat-card.amber { border-left-color:#ffaa00; }
.stat-card.amber .stat-value { color:#ffaa00; }
.stat-card.amber .stat-label { color:#7a5a00; }
.stat-card.blue  { border-left-color:#00aaff; }
.stat-card.blue  .stat-value { color:#00aaff; }
.stat-card.blue  .stat-label { color:#005a88; }
.status-row {
    display:flex; align-items:center; gap:.5rem;
    font-family:'JetBrains Mono',monospace;
    font-size:.7rem; color:#3a7a6a; letter-spacing:.1em; margin-bottom:.6rem;
}
.dot { width:8px; height:8px; border-radius:50%; flex-shrink:0; }
.dot-live    { background:#00ffb4; animation:pulse 1.5s ease-in-out infinite; }
.dot-stopped { background:#ff4060; }
@keyframes pulse {
    0%,100%{opacity:1;box-shadow:0 0 0 0 rgba(0,255,180,.4);}
    50%    {opacity:.7;box-shadow:0 0 0 4px rgba(0,255,180,0);}
}
.section-label {
    font-family:'JetBrains Mono',monospace;
    font-size:.65rem; letter-spacing:.2em; color:#3a5c70;
    text-transform:uppercase; margin:.7rem 0 .35rem;
}
.sparkline-wrap {
    background:#0a1520; border:1px solid #0e2535; border-radius:6px;
    padding:6px 6px 0; display:flex; align-items:flex-end;
    height:68px; gap:2px; overflow:hidden;
}
.sparkline-bar {
    flex:1; border-radius:2px 2px 0 0; background:#00ffb4;
    opacity:.75; min-width:2px;
}
.log-box {
    background:#0a1520; border:1px solid #0e2535; border-radius:8px;
    padding:.7rem .9rem; font-family:'JetBrains Mono',monospace;
    font-size:.68rem; color:#3a7a6a; max-height:160px; overflow-y:auto;
}
.log-entry { margin-bottom:.22rem; }
.log-entry .ts { color:#1a3a50; margin-right:.5rem; }
.log-entry .ev { color:#00ffb4; }
.stButton>button {
    background:#0d1a24 !important; border:1px solid #0e2535 !important;
    color:#00ffb4 !important; font-family:'JetBrains Mono',monospace !important;
    font-size:.75rem !important; letter-spacing:.15em !important;
    border-radius:6px !important; padding:.5rem 1.2rem !important;
    transition:all .2s !important;
}
.stButton>button:hover {
    border-color:#00ffb4 !important;
    box-shadow:0 0 12px rgba(0,255,180,.2) !important;
}
[data-testid="stSlider"] label,
[data-testid="stSelectbox"] label {
    color:#3a7a6a !important; font-size:.7rem !important; letter-spacing:.1em !important;
}
#MainMenu,footer,header { visibility:hidden; }
div[data-testid="stDecoration"] { display:none; }
</style>
""", unsafe_allow_html=True)


# ═══════════════════════════════════════════════════════════════════════════
#  HELPERS
# ═══════════════════════════════════════════════════════════════════════════

def _make_no_signal_frame() -> bytes:
    """Pre-baked JPEG streamed while the camera is off (avoids browser reconnects)."""
    img = np.zeros((480, 640, 3), dtype=np.uint8)
    img[:] = (10, 20, 26)
    img[::4] = (8, 16, 20)          # subtle scanline texture
    cv2.putText(img, "NO  SIGNAL", (175, 222),
                cv2.FONT_HERSHEY_SIMPLEX, 1.8, (22, 55, 68), 2, cv2.LINE_AA)
    cv2.putText(img, "start the camera to begin", (178, 268),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (18, 48, 60), 1, cv2.LINE_AA)
    _, jpg = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 70])
    return jpg.tobytes()


# ═══════════════════════════════════════════════════════════════════════════
#  GLOBAL STATE  (survives Streamlit reruns via cache_resource)
# ═══════════════════════════════════════════════════════════════════════════

@st.cache_resource
def _get_global_state() -> dict:
    with socket.socket() as s:
        s.bind(("", 0))
        port = s.getsockname()[1]

    no_signal = _make_no_signal_frame()
    lock      = threading.Lock()
    return {
        # ── synchronisation ──────────────────────────────────────────────
        "lock":       lock,
        # Condition wrapping the same lock; notified on every new frame.
        # MJPEG handlers block here instead of polling.
        "frame_cond": threading.Condition(lock),
        "stop_event": threading.Event(),
        # ── thread handle ────────────────────────────────────────────────
        "thread":     None,
        "running":    False,
        # ── video ────────────────────────────────────────────────────────
        "frame":          no_signal,   # current JPEG bytes (never None)
        "frame_id":       0,           # increments on every new frame
        "no_signal_frame": no_signal,
        # ── stats ────────────────────────────────────────────────────────
        "current":  0,
        "peak":     0,
        "total":    0,
        "fps":      0.0,
        "history":  deque(maxlen=60),
        "log":      deque(maxlen=30),
        "error":    "",
        "mjpeg_port": port,
    }

_G = _get_global_state()


# ═══════════════════════════════════════════════════════════════════════════
#  MJPEG SERVER  — event-driven, zero busy-wait
# ═══════════════════════════════════════════════════════════════════════════

class _MJPEGHandler(BaseHTTPRequestHandler):
    """
    Each browser connection runs one instance of this handler in its own
    thread (HTTPServer default).  The handler blocks on Condition.wait_for()
    and wakes up only when a new frame_id is published by the inference
    thread.  Idle CPU is negligible compared to the original polling loop.
    """

    def do_GET(self):
        if self.path != "/stream":
            self.send_error(404)
            return

        self.send_response(200)
        self.send_header("Content-Type",  "multipart/x-mixed-replace; boundary=frame")
        self.send_header("Cache-Control", "no-cache")
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Connection",    "keep-alive")
        self.end_headers()

        last_id = -1
        cond    = _G["frame_cond"]

        try:
            while True:
                with cond:
                    # Block until frame_id changes or 0.5 s timeout (keepalive).
                    cond.wait_for(lambda: _G["frame_id"] != last_id, timeout=0.5)
                    last_id = _G["frame_id"]
                    jpg     = _G["frame"]   # snapshot under lock (fast copy)

                # Write happens outside the lock to not block the inference thread.
                self.wfile.write(
                    b"--frame\r\nContent-Type: image/jpeg\r\n\r\n" + jpg + b"\r\n"
                )
                self.wfile.flush()
        except (BrokenPipeError, ConnectionResetError, OSError):
            pass  # client disconnected — normal

    def log_message(self, *_):
        pass   # suppress access logs


@st.cache_resource
def _start_mjpeg_server():
    server = HTTPServer(("127.0.0.1", _G["mjpeg_port"]), _MJPEGHandler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    return server

_start_mjpeg_server()

# Immediately notify any waiting MJPEG client about the initial no-signal frame.
with _G["frame_cond"]:
    _G["frame_id"] = 1
    _G["frame_cond"].notify_all()


# ═══════════════════════════════════════════════════════════════════════════
#  MODEL LOADER
# ═══════════════════════════════════════════════════════════════════════════

@st.cache_resource(show_spinner="Loading YOLOv8 weights…")
def load_yolo(model_name: str):
    import torch
    from ultralytics import YOLO
    model = YOLO(model_name)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model.to(device)
    # Warmup: compile CUDA kernels now so the first real frame isn't slow.
    dummy = torch.zeros(1, 3, 640, 640).to(device)
    if device == "cuda":
        with torch.no_grad():
            model.predict(dummy, verbose=False)
    return model, device


# ═══════════════════════════════════════════════════════════════════════════
#  INFERENCE THREAD
# ═══════════════════════════════════════════════════════════════════════════

def _run(model, device: str, confidence: float) -> None:
    # ── open camera ──────────────────────────────────────────────────────
    cap = None
    for idx in range(3):
        c = cv2.VideoCapture(idx)
        if c.isOpened():
            cap = c
            break
        c.release()

    if cap is None:
        with _G["lock"]:
            _G["error"]   = "Cannot open webcam. Grant camera permissions and retry."
            _G["running"] = False
        return

    cap.set(cv2.CAP_PROP_FRAME_WIDTH,  640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
    cap.set(cv2.CAP_PROP_BUFFERSIZE,   1)
    cap.set(cv2.CAP_PROP_FPS,          30)

    stop = _G["stop_event"]
    cond = _G["frame_cond"]

    # ── drop-oldest capture queue ─────────────────────────────────────────
    # maxsize=1 means YOLO always gets the *newest* camera frame.
    # The capture thread discards the previously queued frame if YOLO
    # hasn't consumed it yet (YOLO slower than camera → no backlog).
    frame_q: queue.Queue = queue.Queue(maxsize=1)

    def _capture() -> None:
        while not stop.is_set():
            ret, f = cap.read()
            if not ret:
                time.sleep(0.01)
                continue
            try:
                frame_q.get_nowait()   # drop stale frame
            except queue.Empty:
                pass
            frame_q.put(f)
        cap.release()

    threading.Thread(target=_capture, daemon=True).start()

    # ── sliding-window FPS (last 30 frame timestamps) ─────────────────────
    ts_window: deque  = deque(maxlen=30)
    seen_ids:  set    = set()   # unique track IDs observed this session

    use_half = device == "cuda"   # constant — computed once

    while not stop.is_set():
        try:
            frame = frame_q.get(timeout=0.5)
        except queue.Empty:
            continue

        # ── inference + ByteTrack (person class only) ───────────────────
        try:
            results = model.track(
                frame, classes=[0], conf=confidence,
                iou=0.45, imgsz=640, verbose=False,
                persist=True, tracker="bytetrack.yaml",
                half=use_half,
            )[0]
        except Exception as exc:
            with _G["lock"]:
                _G["error"]   = f"Inference error: {exc}"
                _G["running"] = False
            stop.set()
            break

        boxes      = results.boxes
        track_ids  = (boxes.id.int().tolist()
                      if boxes.id is not None else [None] * len(boxes))
        count      = len(boxes)
        vis        = frame.copy()

        # ── draw bounding boxes ──────────────────────────────────────────
        for box, tid in zip(boxes, track_ids):
            x1, y1, x2, y2 = map(int, box.xyxy[0])
            sc  = float(box.conf[0])
            col = (0, 255, 180)

            # Box + corner brackets
            cv2.rectangle(vis, (x1, y1), (x2, y2), col, 2)
            for cx, cy, dx, dy in [
                (x1, y1, 1, 1), (x2, y1, -1, 1),
                (x1, y2, 1, -1), (x2, y2, -1, -1),
            ]:
                cv2.line(vis, (cx, cy), (cx + dx * 12, cy), col, 3)
                cv2.line(vis, (cx, cy), (cx, cy + dy * 12), col, 3)

            # Confidence + track-ID label pill
            lbl = f"#{tid}  {sc:.0%}" if tid is not None else f"{sc:.0%}"
            (lw, lh), _ = cv2.getTextSize(lbl, cv2.FONT_HERSHEY_SIMPLEX, 0.45, 1)
            cv2.rectangle(vis, (x1, y1 - lh - 8), (x1 + lw + 6, y1), col, -1)
            cv2.putText(vis, lbl, (x1 + 3, y1 - 3),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 0), 1, cv2.LINE_AA)

        # ── sliding-window FPS ───────────────────────────────────────────
        now = time.perf_counter()
        ts_window.append(now)
        fps_val = (
            (len(ts_window) - 1) / (ts_window[-1] - ts_window[0])
            if len(ts_window) > 1 else 0.0
        )

        # ── OSD overlay ─────────────────────────────────────────────────
        ts_str = datetime.now().strftime("%H:%M:%S")
        cv2.putText(vis, f"PEOPLE: {count}", (14, 40),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 255, 180), 2, cv2.LINE_AA)
        cv2.putText(vis, f"FPS {fps_val:.1f}   {ts_str}", (14, 68),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.48, (58, 124, 112), 1, cv2.LINE_AA)

        # ── JPEG encode (outside lock — this is the slow step) ───────────
        ok, jpg_arr = cv2.imencode(".jpg", vis, [cv2.IMWRITE_JPEG_QUALITY, 85])
        if not ok:
            continue
        jpg = jpg_arr.tobytes()

        # ── publish frame + notify MJPEG handlers ────────────────────────
        # Lock is held only for the brief dictionary update.
        with cond:
            _G["frame"]    = jpg
            _G["frame_id"] = _G["frame_id"] + 1   # new ID wakes MJPEG handlers
            _G["current"]  = count
            _G["fps"]      = round(fps_val, 1)
            if count > _G["peak"]:
                _G["peak"] = count
            # Only count genuinely new track IDs, not frame-to-frame deltas.
            new_ids = {tid for tid in track_ids if tid is not None} - seen_ids
            if new_ids:
                seen_ids |= new_ids
                diff = len(new_ids)
                _G["total"] += diff
                _G["log"].appendleft(
                    f'<span class="ts">{ts_str}</span>'
                    f'<span class="ev">+{diff} new — now {count} visible</span>'
                )
            _G["history"].append(count)
            cond.notify_all()


    # ── clean exit: restore no-signal frame immediately ──────────────────
    if device == "cuda":
        torch.cuda.empty_cache()   # release VRAM fragments after stop
    with cond:
        _G["running"] = False
        _G["frame"]   = _G["no_signal_frame"]
        _G["frame_id"] = _G["frame_id"] + 1
        cond.notify_all()


# ─── Session state ────────────────────────────────────────────────────────────
if "conf" not in st.session_state:
    st.session_state.conf       = 0.45
    st.session_state.model_name = "yolov8n.pt"
ss = st.session_state


# ═══════════════════════════════════════════════════════════════════════════
#  UI
# ═══════════════════════════════════════════════════════════════════════════

st.markdown('<div class="dash-title">▸ Live People Counter</div>', unsafe_allow_html=True)
st.markdown(
    '<div class="dash-subtitle">YOLOv8 · Webcam Feed · Real-time Detection</div>',
    unsafe_allow_html=True,
)

# ── Video column — always renders the EXACT same HTML string ─────────────────
# Because the string is constant, Streamlit's React frontend never diffs it
# as "changed" → the iframe is never torn down → the MJPEG connection is
# never dropped → ZERO flicker on Start/Stop/fragment-rerun.
#
# When stopped the server streams the pre-baked no-signal JPEG at ~2 fps
# (Condition timeout), so the browser sees a static image rather than a
# broken/loading indicator.
MJPEG_URL   = f"http://localhost:{_G['mjpeg_port']}/stream"
_EMBED_HTML = (
    "<style>*{margin:0;padding:0;overflow:hidden}"
    f"body{{background:#080c10}}</style>"
    f'<img src="{MJPEG_URL}" '
    'style="width:100%;display:block;border-radius:8px;'
    'border:1px solid #0e2535;image-rendering:auto;" '
    'alt="camera feed">'
)

vid_col, panel_col = st.columns([2.6, 2], gap="medium")

with vid_col:
    # Main-script element → never touched by fragment reruns.
    st.components.v1.html(_EMBED_HTML, height=375, scrolling=False)


# ── Live panel: status + stats + controls ─────────────────────────────────────
# Runs every second via run_every; st.rerun() inside a fragment is scoped
# to the fragment only — the video iframe above is untouched.

@st.fragment(run_every=1.0)
def _live_panel() -> None:
    # Snapshot all state under lock once, then render outside the lock.
    with _G["lock"]:
        running  = _G["running"]
        current  = _G["current"]
        peak     = _G["peak"]
        total    = _G["total"]
        fps_val  = _G["fps"]
        history  = list(_G["history"])
        log_list = list(_G["log"])
        error    = _G["error"]

    stats_c, ctrl_c = st.columns([1.1, 1], gap="medium")

    # ── STATS ─────────────────────────────────────────────────────────────
    with stats_c:
        dot = "dot dot-live" if running else "dot dot-stopped"
        lbl = "LIVE" if running else "STOPPED"
        st.markdown(
            f'<div class="status-row"><div class="{dot}"></div>{lbl}</div>',
            unsafe_allow_html=True,
        )

        for cls, label, val, unit in [
            ("",      "Current count",  current, "ppl"),
            ("amber", "Peak count",     peak,    "ppl"),
            ("blue",  "Total detected", total,   "evt"),
            ("",      "FPS",            fps_val, ""),
        ]:
            u = f'<span class="stat-unit">{unit}</span>' if unit else ""
            st.markdown(
                f'<div class="stat-card {cls}">'
                f'<div class="stat-label">{label}</div>'
                f'<div class="stat-value">{val}{u}</div></div>',
                unsafe_allow_html=True,
            )

        # Pure-CSS sparkline — no Vega-Lite rerender, no layout flash.
        if history:
            st.markdown('<div class="section-label">History</div>', unsafe_allow_html=True)
            max_h = max(history) or 1
            bars  = "".join(
                f'<div class="sparkline-bar" style="height:{max(2,int(v/max_h*56))}px"></div>'
                for v in history
            )
            st.markdown(
                f'<div class="sparkline-wrap">{bars}</div>',
                unsafe_allow_html=True,
            )

        if log_list:
            st.markdown('<div class="section-label">Event log</div>', unsafe_allow_html=True)
            html = "".join(f'<div class="log-entry">{e}</div>' for e in log_list[:8])
            st.markdown(f'<div class="log-box">{html}</div>', unsafe_allow_html=True)

    # ── CONTROLS ──────────────────────────────────────────────────────────
    with ctrl_c:
        st.markdown('<div class="section-label">Model</div>', unsafe_allow_html=True)
        choices      = ["yolov8n.pt", "yolov8s.pt", "yolov8m.pt"]
        model_choice = st.selectbox(
            "Model", choices,
            index=choices.index(ss.model_name),
            label_visibility="collapsed",
            disabled=running,
        )
        ss.model_name = model_choice

        st.markdown('<div class="section-label">Confidence threshold</div>',
                    unsafe_allow_html=True)
        ss.conf = st.slider(
            "Conf", 0.10, 0.90, ss.conf, 0.05,
            label_visibility="collapsed", disabled=running,
        )

        st.markdown("&nbsp;", unsafe_allow_html=True)
        ca, cb = st.columns(2)
        with ca:
            start_btn = st.button("▶ START", disabled=running,     use_container_width=True)
        with cb:
            stop_btn  = st.button("■ STOP",  disabled=not running, use_container_width=True)

        reset_btn = st.button("↺ RESET STATS", use_container_width=True, disabled=running)

        if error:
            st.markdown(
                f'<div style="margin-top:.8rem;padding:.6rem .8rem;background:#1a0810;'
                f'border:1px solid #ff4060;border-radius:6px;font-family:JetBrains Mono,'
                f'monospace;font-size:.65rem;color:#ff4060;">{error}</div>',
                unsafe_allow_html=True,
            )

        st.markdown(
            '<div class="section-label" style="margin-top:1.2rem">Model info</div>',
            unsafe_allow_html=True,
        )
        info = {
            "yolov8n.pt": ("Nano",   "~6 MB",  "fastest"),
            "yolov8s.pt": ("Small",  "~22 MB", "balanced"),
            "yolov8m.pt": ("Medium", "~52 MB", "accurate"),
        }
        nm, sz, tag = info[model_choice]
        dev_label = "CUDA (RTX)" if torch.cuda.is_available() else "CPU"
        dev_color = "#00ffb4" if torch.cuda.is_available() else "#ffaa00"
        st.markdown(
            f'<div style="font-family:JetBrains Mono,monospace;font-size:.65rem;'
            f'color:#3a7a6a;line-height:1.8;">'
            f'<b style="color:#00ffb4">{nm}</b><br>Size: {sz}<br>'
            f'Profile: {tag}<br>Classes: person only<br>'
            f'Device: <b style="color:{dev_color}">{dev_label}</b></div>',
            unsafe_allow_html=True,
        )

    # ── button logic (runs after rendering to avoid stale-state reads) ────

    if reset_btn and not running:
        _G["stop_event"].clear()
        with _G["frame_cond"]:
            _G["current"] = 0
            _G["peak"]    = 0
            _G["total"]   = 0
            _G["fps"]     = 0.0
            _G["error"]   = ""
            _G["history"].clear()
            _G["log"].clear()
            # Restore no-signal frame
            _G["frame"]    = _G["no_signal_frame"]
            _G["frame_id"] = _G["frame_id"] + 1
            _G["frame_cond"].notify_all()
        st.rerun()

    if start_btn and not running:
        # Clean up any lingering thread from a previous run.
        old = _G.get("thread")
        if old and old.is_alive():
            _G["stop_event"].set()
            old.join(timeout=2.0)
        try:
            mdl, dev = load_yolo(ss.model_name)
        except Exception as exc:
            with _G["lock"]:
                _G["error"] = f"Model load failed: {exc}"
        else:
            _G["stop_event"].clear()
            with _G["lock"]:
                _G["running"] = True
                _G["error"]   = ""
            t = threading.Thread(target=_run, args=(mdl, dev, ss.conf), daemon=True)
            _G["thread"] = t
            t.start()
        st.rerun()   # fragment-scoped → video iframe untouched

    if stop_btn and running:
        _G["stop_event"].set()
        # Poll briefly — inference thread sets running=False on exit.
        deadline = time.monotonic() + 1.0
        while time.monotonic() < deadline:
            time.sleep(0.05)
            with _G["lock"]:
                if not _G["running"]:
                    break
        st.rerun()   # fragment-scoped → video iframe untouched


with panel_col:
    _live_panel()