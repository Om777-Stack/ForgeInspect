"""
ForgeInspect Live - webcam steel surface defect inspection (train-real2, YOLOv8s)

Run from the project folder:
    D:\\project\\conda\\envs\\steeldefect\\python.exe forgeinspect_app.py

Modes (selector at the top of the side panel):
    Capture - live view with detections; P = capture, S = save, R = retake
    Video   - V = start/stop recording; or analyze an existing video file
    Live    - continuous detection, nothing saved
After Save in Capture mode a one-page report (raw + detected views, defect table, classification)
is created when defects were found: Open report shows it inside the app; PNG + PDF go to demo_captures\reports.
Q = quit (Esc closes the report). Drag on the video to set the inspection zone.
Camera dropdown (side panel) switches between laptop camera and USB webcam.
"""
import os
import sys
import csv
import json
import time
import threading
import subprocess
from collections import deque

import cv2
import numpy as np
import torch
import tkinter as tk
from tkinter import filedialog
import customtkinter as ctk
from PIL import Image, ImageDraw, ImageFont, ImageTk
from ultralytics import YOLO

# ---------------- Settings ----------------
CAM_CHOICES = [0, 1, 2]      # camera numbers shown in the Camera dropdown
CAM_DEFAULT = 1              # used only on the very first run; after that the last pick is remembered
CAM_FILE = "camera_choice.json"
MODES = ["Capture", "Video", "Live"]
MODE_DEFAULT = "Capture"
MODE_FILE = "mode_choice.json"
FRAME_W, FRAME_H = 640, 480
HERE = os.path.dirname(os.path.abspath(__file__))


def pick_weights(trained, shipped):
    """Use a locally trained model if there is one, else the file in weights/."""
    local = os.path.join(HERE, "runs", *trained.split("/"))
    return local if os.path.exists(local) else os.path.join(HERE, "weights", shipped)


MODEL_PATH = pick_weights("detect/train-real2/weights/best.pt", "real2_best.pt")
GATE_PATH = pick_weights("classify/gate/weights/best.pt", "gate_best.pt")
CONF = 0.20            # minimum confidence for a box (score is never shown)
IMGSZ = 640
REC_FPS = 15.0         # saved videos always play at real speed
MAX_BOX_FRAC = 0.40    # size limit: drop boxes bigger than 40% of the inspected area
STEADY_FRAMES = 3      # steady check: box must appear in 3 frames in a row
STEADY_IOU = 0.3       # how much a box must overlap its position in the previous frame
ZONE_FILE = "inspection_zone.json"
CLEAN_IMG_DIR = os.path.join("real_data", "images")    # training data, no boxes
CLEAN_VID_DIR = os.path.join("real_data", "videos")
DEMO_DIR = "demo_captures"                             # what the screen showed
LOG_FILE = os.path.join(DEMO_DIR, "capture_log.csv")   # one row per saved capture
REPORT_DIR = os.path.join(DEMO_DIR, "reports")         # report PNG + PDF for captures with defects
REPORT_META_FILE = "report_meta.json"                  # remembers sample id / steel grade / inspector
MODEL_LABEL = "train-real2 · YOLOv8s"

FONT = cv2.FONT_HERSHEY_SIMPLEX
UI_BG = "#0f1115"
PANEL_BG = "#171a21"
CARD_BG = "#1f232c"
MUTED = "#8b93a7"
ACCENT = "#3b82f6"
GOOD = "#22c55e"
BAD = "#ef4444"
# One fixed, high-visibility colour per class (RGB hex): red, orange, green, cyan, yellow, pink
CLASS_HEX = ["#ff3b3b", "#ff9f1a", "#2ee66b", "#1ad1ff", "#ffe11a", "#ff4fd8"]


# ---------------- Helpers ----------------
def timestamp():
    t = time.time()
    return time.strftime("%Y%m%d-%H%M%S", time.localtime(t)) + "-%03d" % int((t % 1) * 1000)


def pretty(name):
    return name.replace("_", " ").title()


def hex_color(cls_id):
    return CLASS_HEX[cls_id % len(CLASS_HEX)]


def bgr_color(cls_id):
    h = hex_color(cls_id)
    return (int(h[5:7], 16), int(h[3:5], 16), int(h[1:3], 16))


def iou(a, b):
    ix1, iy1 = max(a[0], b[0]), max(a[1], b[1])
    ix2, iy2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0, ix2 - ix1) * max(0, iy2 - iy1)
    if inter == 0:
        return 0.0
    area_a = (a[2] - a[0]) * (a[3] - a[1])
    area_b = (b[2] - b[0]) * (b[3] - b[1])
    return inter / float(area_a + area_b - inter)


def default_zone(w, h):
    return [int(w * 0.20), int(h * 0.15), int(w * 0.80), int(h * 0.85)]


def _read_zones():
    """Zones are stored per camera: {"0": [x1,y1,x2,y2], "1": [...]}. An old single-zone file counts as camera 0."""
    try:
        with open(ZONE_FILE) as f:
            data = json.load(f)
        if isinstance(data, list):
            return {"0": data}
        if isinstance(data, dict):
            return data
    except Exception:
        pass
    return {}


def load_zone(w, h, cam):
    try:
        z = [int(v) for v in _read_zones().get(str(cam), [])]
        if len(z) == 4 and 0 <= z[0] < z[2] <= w and 0 <= z[1] < z[3] <= h:
            return z
    except Exception:
        pass
    return default_zone(w, h)


def save_zone(zone, cam):
    try:
        data = _read_zones()
        data[str(cam)] = [int(v) for v in zone]
        with open(ZONE_FILE, "w") as f:
            json.dump(data, f)
    except Exception:
        pass


def load_camera():
    try:
        with open(CAM_FILE) as f:
            idx = int(json.load(f)["index"])
        if idx in CAM_CHOICES:
            return idx
    except Exception:
        pass
    return CAM_DEFAULT


def save_camera(idx):
    try:
        with open(CAM_FILE, "w") as f:
            json.dump({"index": int(idx)}, f)
    except Exception:
        pass


def load_mode():
    try:
        with open(MODE_FILE) as f:
            m = json.load(f)["mode"]
        if m in MODES:
            return m
    except Exception:
        pass
    return MODE_DEFAULT


def save_mode(m):
    try:
        with open(MODE_FILE, "w") as f:
            json.dump({"mode": m}, f)
    except Exception:
        pass


def load_meta():
    try:
        with open(REPORT_META_FILE, encoding="utf-8") as f:
            m = json.load(f)
        return {k: str(m.get(k, "")) for k in ("sample_id", "steel_grade", "inspector")}
    except Exception:
        return {"sample_id": "", "steel_grade": "", "inspector": ""}


def save_meta(m):
    try:
        with open(REPORT_META_FILE, "w", encoding="utf-8") as f:
            json.dump(m, f)
    except Exception:
        pass


def open_folder(path):
    os.makedirs(path, exist_ok=True)
    if sys.platform.startswith("win"):
        os.startfile(os.path.abspath(path))
    else:
        subprocess.Popen(["xdg-open", os.path.abspath(path)])


class PlateGate:
    """Steel / not_steel classifier. The state flips only after `need` frames in a row disagree with it."""
    def __init__(self, need=5):
        self.model = None
        self.need = need
        self.streak = 0
        self.present = False

    def update(self, frame):
        if self.model is None:
            from ultralytics import YOLO
            self.model = YOLO(GATE_PATH)
        r = self.model.predict(frame, imgsz=224, verbose=False)[0]
        steel = r.names[r.probs.top1] == "steel"
        if steel == self.present:
            self.streak = 0
        else:
            self.streak += 1
            if self.streak >= self.need:
                self.present, self.streak = steel, 0
        return self.present


GATE = PlateGate()


def merge_same_class(dets, confs, max_area):
    """Join overlapping boxes of one class, unless the joined box would exceed max_area."""
    boxes = [(d, confs[d]) for d in dets]
    changed = True
    while changed:
        changed = False
        for i in range(len(boxes)):
            for j in range(i + 1, len(boxes)):
                (a, p), (b, q) = boxes[i], boxes[j]
                if a[4] != b[4] or min(a[2], b[2]) <= max(a[0], b[0]) or min(a[3], b[3]) <= max(a[1], b[1]):
                    continue
                u = (min(a[0], b[0]), min(a[1], b[1]), max(a[2], b[2]), max(a[3], b[3]), a[4])
                if (u[2] - u[0]) * (u[3] - u[1]) > max_area:
                    continue
                boxes[i] = (u, max(p, q))
                del boxes[j]
                changed = True
                break
            if changed:
                break
    return [d for d, _ in boxes], dict(boxes)


def render(frame, dets, zone, show_boxes, names):
    """Draw the inspection zone and coloured boxes. Labels show class only, no score."""
    out = frame.copy()
    if zone is not None:
        x1, y1, x2, y2 = zone
        dim = cv2.convertScaleAbs(out, alpha=0.35)
        dim[y1:y2, x1:x2] = out[y1:y2, x1:x2]
        out = dim
        L = max(12, min(x2 - x1, y2 - y1) // 8)
        for (cx, cy, dx, dy) in ((x1, y1, 1, 1), (x2, y1, -1, 1), (x1, y2, 1, -1), (x2, y2, -1, -1)):
            cv2.line(out, (cx, cy), (cx + dx * L, cy), (255, 255, 255), 2, cv2.LINE_AA)
            cv2.line(out, (cx, cy), (cx, cy + dy * L), (255, 255, 255), 2, cv2.LINE_AA)
    if show_boxes:
        h, w = out.shape[:2]
        for (bx1, by1, bx2, by2, c) in dets:
            col = bgr_color(c)
            cv2.rectangle(out, (bx1, by1), (bx2, by2), col, 2, cv2.LINE_AA)
            label = pretty(names.get(c, str(c)))
            (tw, th), _ = cv2.getTextSize(label, FONT, 0.5, 1)
            lx = min(bx1, max(0, w - tw - 8))
            ly = by1 - th - 8 if by1 - th - 8 >= 0 else by1
            cv2.rectangle(out, (lx, ly), (lx + tw + 8, ly + th + 8), col, -1)
            lum = 0.114 * col[0] + 0.587 * col[1] + 0.299 * col[2]
            txt = (0, 0, 0) if lum > 150 else (255, 255, 255)
            cv2.putText(out, label, (lx + 4, ly + th + 3), FONT, 0.5, txt, 1, cv2.LINE_AA)
    return out


# ---------------- Camera + detection thread ----------------
class Detector(threading.Thread):
    def __init__(self, model, device, cam_index):
        super().__init__(daemon=True)
        self.model = model
        self.device = device
        self.cam_index = cam_index
        self.cam_request = None   # set by the UI to switch camera
        self.names = model.names
        self.lock = threading.Lock()
        self.running = True
        # settings written by the UI
        self.zone = None
        self.use_zone = True
        self.use_size = True
        self.use_steady = True
        self.show_boxes = True
        self.rec_request = None
        # results read by the UI
        self.latest = None
        self.frame_id = 0
        self.status = "Starting camera..."
        self.cam_ok = False
        self.fps = 0.0
        self.recording = False
        self.rec_start = 0.0
        self.message = None
        # internal
        self.history = deque(maxlen=STEADY_FRAMES)
        self.clean_writer = None
        self.demo_writer = None
        self.rec_size = None
        self.rec_written = 0
        self.clean_path = ""
        self.demo_path = ""
        # video-file analysis (runs inside this thread while the live view is paused)
        self.job_request = None
        self.job_cancel = False
        self.job_active = False
        self.job_pct = 0.0
        self.job_frames = 0
        self.job_name = ""
        self.job_summary = None
        self.live_size = None

    def stop(self):
        self.running = False

    def _open_camera(self):
        idx = self.cam_index
        cap = cv2.VideoCapture(idx, cv2.CAP_DSHOW) if sys.platform.startswith("win") else cv2.VideoCapture(idx)
        if not cap.isOpened():
            cap.release()
            return None
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, FRAME_W)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, FRAME_H)
        return cap

    def _detect(self, frame, zone):
        if zone is not None:
            x1, y1, x2, y2 = zone
            region = frame  # full-frame detection
            ox, oy = 0, 0
        else:
            region = frame
            ox, oy = 0, 0
        res = self.model.predict(region, imgsz=IMGSZ, conf=CONF, device=self.device, verbose=False)[0]
        dets, confs = [], {}
        for b in res.boxes:
            bx1, by1, bx2, by2 = [int(v) for v in b.xyxy[0]]
            det = (bx1 + ox, by1 + oy, bx2 + ox, by2 + oy, int(b.cls[0]))
            dets.append(det)
            confs[det] = float(b.conf[0])
        if zone is not None:
            dets = [d for d in dets
                    if x1 <= (d[0] + d[2]) / 2 <= x2 and y1 <= (d[1] + d[3]) / 2 <= y2]
        dets, confs = merge_same_class(dets, confs, MAX_BOX_FRAC * region.shape[0] * region.shape[1])
        return dets, region.shape[0] * region.shape[1], confs

    def _start_recording(self, frame):
        name = timestamp()
        h, w = frame.shape[:2]
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        self.clean_path = os.path.join(CLEAN_VID_DIR, name + ".mp4")
        self.demo_path = os.path.join(DEMO_DIR, name + "-boxes.mp4")
        self.clean_writer = cv2.VideoWriter(self.clean_path, fourcc, REC_FPS, (w, h))
        self.demo_writer = cv2.VideoWriter(self.demo_path, fourcc, REC_FPS, (w, h))
        if not (self.clean_writer.isOpened() and self.demo_writer.isOpened()):
            self._close_writers()
            self.message = ("Could not start recording (video writer failed)", BAD)
            return
        self.rec_size = (w, h)
        self.rec_written = 0
        self.rec_start = time.time()
        self.recording = True

    def _close_writers(self):
        for wr in (self.clean_writer, self.demo_writer):
            if wr is not None:
                wr.release()
        self.clean_writer = self.demo_writer = None

    def _stop_recording(self):
        was = self.recording
        self.recording = False
        self._close_writers()
        if was:
            self.message = ("Video saved: " + self.clean_path, GOOD)

    def _run_job(self, path):
        """Run detection over a video file and save an annotated copy + a short summary."""
        cap = cv2.VideoCapture(path)
        if not cap.isOpened():
            cap.release()
            self.message = ("Could not open video: " + os.path.basename(path), BAD)
            return
        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        fps = cap.get(cv2.CAP_PROP_FPS) or REC_FPS
        w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        stem = os.path.splitext(os.path.basename(path))[0]
        out_path = os.path.join(DEMO_DIR, stem + "-analyzed.mp4")
        sum_path = os.path.join(DEMO_DIR, stem + "-summary.txt")
        writer = cv2.VideoWriter(out_path, cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
        if not writer.isOpened():
            writer.release()
            cap.release()
            self.message = ("Could not create the output video", BAD)
            return
        with self.lock:
            # the saved zone belongs to the live camera: use it only if the file has the same frame size
            zone = list(self.zone) if (self.use_zone and self.zone is not None and self.live_size == (w, h)) else None
            use_size, use_steady, show = self.use_size, self.use_steady, self.show_boxes
            self.job_active = True
            self.job_pct = 0.0
            self.job_frames = 0
            self.job_name = stem
            self.job_cancel = False
        history = deque(maxlen=STEADY_FRAMES)
        n = with_det = 0
        frames_with = {c: 0 for c in self.names}
        most = {c: 0 for c in self.names}
        cancelled = False
        error = ""
        try:
            while self.running:
                if self.job_cancel:
                    cancelled = True
                    break
                ok, frame = cap.read()
                if not ok or frame is None:
                    break
                raw, area, confs = self._detect(frame, zone)
                if not GATE.update(frame):
                    raw, confs = [], {}
                    history.clear()
                dets = raw
                if use_size:
                    dets = [d for d in dets if (d[2] - d[0]) * (d[3] - d[1]) <= MAX_BOX_FRAC * area]
                history.append(dets)
                if use_steady:
                    if len(history) < STEADY_FRAMES:
                        dets = []
                    else:
                        prev = list(history)[:-1]
                        dets = [d for d in dets if all(any(iou(d, p) >= STEADY_IOU for p in pf) for pf in prev)]
                view = render(frame, dets, zone, show, self.names)
                writer.write(view)
                n += 1
                counts = {}
                for d in dets:
                    counts[d[4]] = counts.get(d[4], 0) + 1
                if dets:
                    with_det += 1
                for c, k in counts.items():
                    frames_with[c] = frames_with.get(c, 0) + 1
                    most[c] = max(most.get(c, 0), k)
                with self.lock:
                    self.latest = {"clean": frame, "view": view, "dets": dets, "raw": len(raw), "size": (w, h),
                                   "zone": zone, "show": show, "cam": self.cam_index, "file": stem, "conf": confs}
                    self.frame_id += 1
                    self.job_frames = n
                    self.job_pct = 100.0 * n / total if total > 0 else 0.0
        except Exception as e:
            error = str(e)[:80]
        finally:
            writer.release()
            cap.release()
        lines = ["ForgeInspect video analysis (model detections, unverified)",
                 "Video: " + os.path.basename(path),
                 "Frames analysed: %d (%.1f s)%s" % (n, n / float(fps), "  - CANCELLED" if cancelled else ""),
                 "Area: " + ("inspection zone" if zone is not None else "full frame"),
                 "Frames with a detection: %d (%.0f%%)" % (with_det, 100.0 * with_det / n if n else 0)]
        for c in sorted(self.names):
            lines.append("  %s: %d frames, up to %d at once" % (pretty(self.names[c]), frames_with.get(c, 0), most.get(c, 0)))
        if error:
            lines.append("Stopped by an error: " + error)
        text = "\n".join(lines)
        try:
            with open(sum_path, "w", encoding="utf-8") as f:
                f.write(text + "\n")
        except Exception:
            pass
        with self.lock:
            self.job_active = False
            self.job_summary = text
            self.latest = None
            self.history.clear()
            self.message = (("Analysis cancelled - partial video saved: " if cancelled else "Analysis saved: ") + out_path,
                            BAD if error else GOOD)

    def run(self):
        os.makedirs(CLEAN_IMG_DIR, exist_ok=True)
        os.makedirs(CLEAN_VID_DIR, exist_ok=True)
        os.makedirs(DEMO_DIR, exist_ok=True)
        try:
            self.status = "Loading model..."
            self.model.predict(np.zeros((FRAME_H, FRAME_W, 3), np.uint8), imgsz=IMGSZ, device=self.device, verbose=False)
        except Exception as e:
            self.status = "Model error: " + str(e)[:60]
            return
        cap = None
        last = time.time()
        while self.running:
            with self.lock:
                cam_req, self.cam_request = self.cam_request, None
                if cam_req is not None and cam_req != self.cam_index:
                    if self.recording:
                        # safety net: the UI already blocks this
                        self.message = ("Stop recording before switching camera", BAD)
                        cam_req = None
                    else:
                        self.cam_index = cam_req
                        self.zone = None            # reloaded for the new camera below
                        self.latest = None
                        self.rec_request = None
                        self.history.clear()
                        self.fps = 0.0
                else:
                    cam_req = None
            if cam_req is not None:
                if cap is not None:
                    cap.release()
                    cap = None
                self.cam_ok = False
                self.status = "Switching camera..."
            with self.lock:
                job, self.job_request = self.job_request, None
                if job is not None and self.recording:
                    self.message = ("Stop recording before analyzing a video", BAD)
                    job = None
            if job is not None:
                self._run_job(job)
                if cap is not None:
                    for _ in range(4):          # drop frames that piled up while the live view was paused
                        cap.read()
                last = time.time()
                continue
            if cap is None:
                cap = self._open_camera()
                if cap is None:
                    self.cam_ok = False
                    self.status = "Camera %d not found - check USB" % self.cam_index
                    time.sleep(1.0)
                    continue
            ok, frame = cap.read()
            if not ok or frame is None:
                self.cam_ok = False
                self.status = "Camera lost - reconnecting..."
                with self.lock:
                    if self.recording:
                        self._stop_recording()
                cap.release()
                cap = None
                time.sleep(0.5)
                continue
            self.cam_ok = True
            self.status = "LIVE"
            h, w = frame.shape[:2]
            self.live_size = (w, h)
            with self.lock:
                if self.zone is None:
                    self.zone = load_zone(w, h, self.cam_index)
                zone = list(self.zone) if self.use_zone else None
                use_size, use_steady, show = self.use_size, self.use_steady, self.show_boxes
                req, self.rec_request = self.rec_request, None
                if req == "start" and self.cam_request is not None:
                    req = None          # camera switch pending: don't start a recording on the old camera

            raw, region_area, confs = self._detect(frame, zone)
            if not GATE.update(frame):
                raw, confs = [], {}
                self.history.clear()
            dets = raw
            if use_size:
                dets = [d for d in dets if (d[2] - d[0]) * (d[3] - d[1]) <= MAX_BOX_FRAC * region_area]
            self.history.append(dets)
            if use_steady:
                if len(self.history) < STEADY_FRAMES:
                    dets = []
                else:
                    prev = list(self.history)[:-1]
                    dets = [d for d in dets if all(any(iou(d, p) >= STEADY_IOU for p in pf) for pf in prev)]

            view = render(frame, dets, zone, show, self.names)

            with self.lock:
                if req == "start" and not self.recording:
                    self._start_recording(frame)
                elif req == "stop" and self.recording:
                    self._stop_recording()
                if self.recording:
                    cf, vf = frame, view
                    if (w, h) != self.rec_size:
                        cf = cv2.resize(frame, self.rec_size)
                        vf = cv2.resize(view, self.rec_size)
                    due = int((time.time() - self.rec_start) * REC_FPS) + 1
                    while self.rec_written < due:
                        self.clean_writer.write(cf)
                        self.demo_writer.write(vf)
                        self.rec_written += 1

                now = time.time()
                dt = now - last
                last = now
                if dt > 0:
                    self.fps = 1.0 / dt if self.fps == 0 else 0.9 * self.fps + 0.1 / dt
                self.latest = {"clean": frame, "view": view, "dets": dets, "raw": len(raw), "size": (w, h),
                               "zone": zone, "show": show, "cam": self.cam_index, "conf": confs}
                self.frame_id += 1

        with self.lock:
            self._stop_recording()
        if cap is not None:
            cap.release()


# ---------------- Report (dashboard) ----------------
REPORT_W = 1400
R_BG, R_CARD, R_INK, R_MUTED, R_LINE = "#eef1f6", "#ffffff", "#111827", "#6b7280", "#e5e7eb"
R_NAVY, R_AMBER, R_AMBER_BG = "#0f172a", "#9a3412", "#fff7ed"

# General industrial-steel reference text. It describes the defect TYPE, not this sample.
CLASS_INFO = {
    "crazing": (
        "A network of fine surface cracks, often hairline and branching, that can look like a web or crazed glaze.",
        "Thermal or mechanical stress during heating, rolling or cooling; fast or uneven cooling; thermal fatigue of the surface layer.",
        "Control reheating and cooling rates, keep roll cooling even, and inspect for and grind out cracked zones before further processing."),
    "inclusion": (
        "Non-metallic particles such as oxides, sulphides or slag that are trapped in or exposed at the steel surface.",
        "Slag or refractory carry-over, deoxidation products, and poor steel cleanliness during casting.",
        "Clean-steel practice (ladle refining, slag control, filtration), and conditioning or scarfing of the affected surface."),
    "patches": (
        "Irregular areas whose colour or texture differs from the surrounding surface, such as stains or uneven oxide.",
        "Uneven oxide or scale, local oxidation or corrosion staining, surface contamination, and uneven descaling.",
        "Improve descaling and surface cleaning, control the reheating atmosphere, and protect the surface during storage."),
    "pitted_surface": (
        "Small craters or pits spread over an area of the surface.",
        "Scale pressed in and then removed, corrosion pitting, and roll surface damage that is imprinted on the steel.",
        "Maintain or change worn rolls, descale effectively, and use corrosion protection (oiling, dry storage)."),
    "rolled-in_scale": (
        "Iron-oxide scale pressed into the surface during rolling, leaving dark, rough or streaky marks.",
        "Incomplete descaling, scale that re-forms before rolling, and rough or dirty rolls.",
        "Use high-pressure descaling, shorten the time between descaling and rolling, and keep rolls clean and cool."),
    "scratches": (
        "Linear marks made by sliding contact between the steel and a harder or rough object.",
        "Handling and transport damage, contact with guides, rolls or conveyors, and debris on rolls.",
        "Smooth and align guides, check roll and conveyor condition, remove debris, and use protective handling and packaging."),
}
DEFAULT_INFO = ("A surface irregularity detected by the model.", "Not listed in the reference table.", "Inspect the area and confirm visually.")

_FONTS = {}


def _font(size, bold=False):
    key = (size, bold)
    if key not in _FONTS:
        cands = ["segoeuib.ttf", "arialbd.ttf", "DejaVuSans-Bold.ttf"] if bold else ["segoeui.ttf", "arial.ttf", "DejaVuSans.ttf"]
        f = None
        for n in cands:
            try:
                f = ImageFont.truetype(n, size)
                break
            except Exception:
                continue
        _FONTS[key] = f if f is not None else ImageFont.load_default()
    return _FONTS[key]


def _wrap(draw, text, font, max_w):
    lines, cur = [], ""
    for word in text.split():
        t = (cur + " " + word).strip()
        if draw.textlength(t, font=font) <= max_w:
            cur = t
        else:
            if cur:
                lines.append(cur)
            cur = word
    if cur:
        lines.append(cur)
    return lines or [""]


def _fit(draw, text, font, max_w):
    if draw.textlength(text, font=font) <= max_w:
        return text
    while len(text) > 1 and draw.textlength(text + "...", font=font) > max_w:
        text = text[:-1]
    return text + "..."


def _rect(draw, box, fill, outline=None, r=14):
    draw.rounded_rectangle(box, radius=r, fill=fill, outline=outline)


def _where(cx, cy, w, h):
    row = "upper" if cy < h / 3.0 else ("lower" if cy > 2 * h / 3.0 else "middle")
    col = "left" if cx < w / 3.0 else ("right" if cx > 2 * w / 3.0 else "centre")
    return "centre" if (row == "middle" and col == "centre") else row + " " + col


def build_report(data, names, meta, report_id, model_label, conf_thr):
    """Draw the one-page inspection dashboard and return it as a PIL image."""
    W, M = REPORT_W, 40
    frame = data["clean"]
    fh, fw = frame.shape[:2]
    dets = sorted(data["dets"], key=lambda d: (d[1] // 60, d[0]))    # reading order: top to bottom, left to right
    confs = data.get("conf") or {}
    zone = data.get("zone")
    zx1, zy1, zx2, zy2 = zone if zone is not None else (0, 0, fw, fh)
    region_area = float(max(1, (zx2 - zx1) * (zy2 - zy1)))
    img = Image.new("RGB", (W, 9000), R_BG)
    d = ImageDraw.Draw(img)
    F = _font

    # ---- header ----
    d.rectangle([0, 0, W, 118], fill=R_NAVY)
    d.text((M, 24), "ForgeInspect", font=F(38, True), fill="#ffffff")
    d.text((M, 72), "Steel Surface Inspection Report", font=F(20), fill="#9ca3af")
    stamp = time.strftime("%d %b %Y  %H:%M:%S")
    for i, (txt, f, col) in enumerate((("Report " + report_id, F(18), "#9ca3af"), (stamp, F(22, True), "#ffffff"))):
        d.text((W - M - d.textlength(txt, font=f), 34 + i * 34), txt, font=f, fill=col)

    # ---- status banner ----
    y = 142
    n = len(dets)
    _rect(d, [M, y, W - M, y + 64], R_AMBER_BG, "#fdba74")
    d.rounded_rectangle([M, y, M + 10, y + 64], radius=5, fill="#f59e0b")
    d.text((M + 30, y + 10), "REVIEW REQUIRED", font=F(22, True), fill=R_AMBER)
    d.text((M + 30, y + 38), "%d defect%s detected by the model. Detections are unverified - confirm them visually."
           % (n, "" if n == 1 else "s"), font=F(17), fill="#7c2d12")
    y += 64 + 20

    # ---- details card ----
    cols = 4
    cw = (W - 2 * M - 48) / cols
    items = [("SAMPLE ID", meta.get("sample_id", "-")), ("STEEL GRADE", meta.get("steel_grade", "-")),
             ("INSPECTOR", meta.get("inspector", "-")), ("CAMERA", "Camera %s" % data.get("cam", "-")),
             ("MODEL", model_label), ("CONFIDENCE THRESHOLD", "%.2f" % conf_thr),
             ("INSPECTED AREA", ("zone %d x %d px" % (zx2 - zx1, zy2 - zy1)) if zone is not None else "full frame"),
             ("FRAME SIZE", "%d x %d px" % (fw, fh))]
    _rect(d, [M, y, W - M, y + 156], R_CARD, R_LINE)
    for i, (lab, val) in enumerate(items):
        cx = M + 24 + (i % cols) * cw
        cy = y + 20 + (i // cols) * 68
        d.text((cx, cy), lab, font=F(13, True), fill=R_MUTED)
        d.text((cx, cy + 22), _fit(d, val or "-", F(20, True), cw - 16), font=F(20, True), fill=R_INK)
    y += 156 + 20

    # ---- raw + detected ----
    gap = 24
    pw = int((W - 2 * M - gap) / 2)
    ph = int(pw * fh / float(fw))
    card_h = 52 + ph + 18
    rgb = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)).resize((pw, ph), Image.LANCZOS)
    det_img = rgb.copy()
    dd = ImageDraw.Draw(det_img)
    sx, sy = pw / float(fw), ph / float(fh)
    if zone is not None:
        x1, y1, x2, y2 = zx1 * sx, zy1 * sy, zx2 * sx, zy2 * sy
        for (a, b, c, e) in ((x1, y1, x2, y1), (x1, y2, x2, y2), (x1, y1, x1, y2), (x2, y1, x2, y2)):
            length = max(abs(c - a), abs(e - b))
            for t in range(0, int(length), 14):
                t2 = min(length, t + 7)
                dd.line([(a + (c - a) * t / length, b + (e - b) * t / length),
                         (a + (c - a) * t2 / length, b + (e - b) * t2 / length)], fill="#ffffff", width=2)
    for i, (bx1, by1, bx2, by2, c) in enumerate(dets, 1):
        col = hex_color(c)
        dd.rectangle([bx1 * sx, by1 * sy, bx2 * sx, by2 * sy], outline=col, width=4)
        label = str(i)
        bw = int(dd.textlength(label, font=F(17, True))) + 14
        bx = min(max(0, bx1 * sx), pw - bw)
        by = max(0, by1 * sy - 26)
        dd.rectangle([bx, by, bx + bw, by + 26], fill=col)
        lum = 0.299 * int(col[1:3], 16) + 0.587 * int(col[3:5], 16) + 0.114 * int(col[5:7], 16)
        dd.text((bx + 7, by + 2), label, font=F(17, True), fill="#000000" if lum > 150 else "#ffffff")
    for k, (title, pic) in enumerate((("RAW CAPTURE", rgb), ("DETECTED  -  %d marked" % n, det_img))):
        x0 = M + k * (pw + gap)
        _rect(d, [x0, y, x0 + pw, y + card_h], R_CARD, R_LINE)
        d.text((x0 + 18, y + 16), title, font=F(15, True), fill=R_MUTED)
        img.paste(pic, (x0, y + 52))
    y += card_h + 20

    # ---- stat cards ----
    mask = np.zeros((fh, fw), np.uint8)
    for (bx1, by1, bx2, by2, c) in dets:
        mask[max(0, by1):max(0, by2), max(0, bx1):max(0, bx2)] = 1
    covered = float(mask[zy1:zy2, zx1:zx2].sum()) / region_area * 100.0
    found = {}
    for dt in dets:
        found[dt[4]] = found.get(dt[4], 0) + 1
    cvals = [confs[dt] for dt in dets if dt in confs]
    stats = [("TOTAL DEFECTS", str(n)), ("DEFECT TYPES", str(len(found))),
             ("AREA MARKED", "%.1f%%" % covered), ("HIGHEST CONFIDENCE", ("%d%%" % round(max(cvals) * 100)) if cvals else "-")]
    sw = (W - 2 * M - 3 * 20) / 4.0
    for i, (lab, val) in enumerate(stats):
        x0 = M + i * (sw + 20)
        _rect(d, [x0, y, x0 + sw, y + 104], R_CARD, R_LINE)
        d.text((x0 + 22, y + 16), lab, font=F(13, True), fill=R_MUTED)
        d.text((x0 + 22, y + 40), val, font=F(44, True), fill=R_INK)
    d.text((M, y + 112), "Area marked = share of the inspected area covered by the boxes (overlaps counted once).", font=F(14), fill=R_MUTED)
    y += 104 + 40

    # ---- chart ----
    order = sorted(found, key=lambda c: (-found[c], c))
    ch = 56 + len(order) * 38 + 14
    _rect(d, [M, y, W - M, y + ch], R_CARD, R_LINE)
    d.text((M + 24, y + 18), "DEFECTS BY TYPE", font=F(15, True), fill=R_MUTED)
    label_w, bar_x = 220, M + 24 + 220
    bar_max = W - M - 90 - bar_x
    for i, c in enumerate(order):
        ry = y + 52 + i * 38
        d.text((M + 24, ry + 3), _fit(d, pretty(names.get(c, str(c))), F(18), label_w - 12), font=F(18), fill=R_INK)
        bl = max(8, int(bar_max * found[c] / float(max(found.values()))))
        d.rounded_rectangle([bar_x, ry + 2, bar_x + bl, ry + 26], radius=6, fill=hex_color(c))
        d.text((bar_x + bl + 12, ry + 1), str(found[c]), font=F(20, True), fill=R_INK)
    y += ch + 20

    # ---- table ----
    max_rows = 18
    shown = dets[:max_rows]
    th = 52 + 40 + len(shown) * 40 + (30 if len(dets) > max_rows else 0) + 12
    _rect(d, [M, y, W - M, y + th], R_CARD, R_LINE)
    d.text((M + 24, y + 18), "DETECTED DEFECTS", font=F(15, True), fill=R_MUTED)
    xs = [M + 24, M + 90, M + 420, M + 660, M + 900, M + 1080]
    ty = y + 52
    d.rectangle([M + 1, ty, W - M - 1, ty + 40], fill="#f3f4f6")
    for x, h_ in zip(xs, ("#", "CLASS", "LOCATION", "SIZE", "% OF AREA", "CONFIDENCE")):
        d.text((x, ty + 11), h_, font=F(13, True), fill=R_MUTED)
    for i, dt in enumerate(shown):
        ry = ty + 40 + i * 40
        if i % 2 == 1:
            d.rectangle([M + 1, ry, W - M - 1, ry + 40], fill="#fafafa")
        bx1, by1, bx2, by2, c = dt
        d.text((xs[0], ry + 9), str(i + 1), font=F(18, True), fill=R_INK)
        d.ellipse([xs[1], ry + 13, xs[1] + 14, ry + 27], fill=hex_color(c))
        d.text((xs[1] + 24, ry + 9), pretty(names.get(c, str(c))), font=F(18), fill=R_INK)
        d.text((xs[2], ry + 9), _where((bx1 + bx2) / 2.0, (by1 + by2) / 2.0, fw, fh), font=F(18), fill=R_INK)
        d.text((xs[3], ry + 9), "%d x %d px" % (bx2 - bx1, by2 - by1), font=F(18), fill=R_INK)
        d.text((xs[4], ry + 9), "%.1f%%" % (100.0 * (bx2 - bx1) * (by2 - by1) / region_area), font=F(18), fill=R_INK)
        d.text((xs[5], ry + 9), ("%d%%" % round(confs[dt] * 100)) if dt in confs else "-", font=F(18, True), fill=R_INK)
    if len(dets) > max_rows:
        d.text((xs[0], ty + 40 + len(shown) * 40 + 6), "... and %d more detections (not listed)" % (len(dets) - max_rows),
               font=F(15), fill=R_MUTED)
    y += th + 20

    # ---- classification ----
    d.text((M, y), "CLASSIFICATION", font=F(15, True), fill=R_MUTED)
    d.text((M + 170, y + 1), "Typical causes in industrial steel (reference). These describe the defect type, not a finding about this sample.",
           font=F(14), fill=R_MUTED)
    y += 34
    colw = (W - 2 * M - 48 - 2 * 28) / 3.0
    for c in order:
        what, cause, fix = CLASS_INFO.get(names.get(c, ""), DEFAULT_INFO)
        wrapped = [_wrap(d, t, F(17), colw) for t in (what, cause, fix)]
        lines = max(len(w) for w in wrapped)
        bh = 22 + 34 + 26 + lines * 25 + 20
        _rect(d, [M, y, W - M, y + bh], R_CARD, R_LINE)
        d.rounded_rectangle([M, y, M + 10, y + bh], radius=5, fill=hex_color(c))
        d.text((M + 34, y + 18), "%s  -  %d detection%s" % (pretty(names.get(c, str(c))), found[c], "" if found[c] == 1 else "s"),
               font=F(22, True), fill=R_INK)
        for k, (lab, w) in enumerate(zip(("WHAT IT IS", "TYPICAL CAUSES", "TYPICAL REMEDIES"), wrapped)):
            x0 = M + 34 + k * (colw + 28)
            d.text((x0, y + 62), lab, font=F(13, True), fill=R_MUTED)
            for j, line in enumerate(w):
                d.text((x0, y + 88 + j * 25), line, font=F(17), fill="#374151")
        y += bh + 16

    # ---- notes ----
    y += 4
    notes = ["Detections come from an AI model (" + model_label + ") and are unverified. A qualified person must confirm them by eye.",
             "Causes and remedies are general references for industrial steel. They are not findings about this sample.",
             "Sizes are marked-box sizes in pixels, not full defect length. No physical calibration has been applied."]
    for t in notes:
        for line in _wrap(d, t, F(14), W - 2 * M):
            d.text((M, y), line, font=F(14), fill=R_MUTED)
            y += 20
        y += 4
    return img.crop((0, 0, W, y + M))


# ---------------- App window ----------------
CAP_HINT = "Watch the Defects list, then press Capture."


def capture_summary(dets, names):
    if not dets:
        return "Captured: no defects detected."
    counts = {}
    for d in dets:
        counts[d[4]] = counts.get(d[4], 0) + 1
    parts = ["%s %d" % (pretty(names.get(c, str(c))), counts[c]) for c in sorted(counts)]
    return "Captured: %d detection%s - %s" % (len(dets), "" if len(dets) == 1 else "s", ", ".join(parts))


class App(ctk.CTk):
    def __init__(self, model, device, device_name):
        super().__init__()
        self.title("ForgeInspect")
        self.geometry("1240x760")
        self.minsize(1000, 640)
        self.configure(fg_color=UI_BG)
        if sys.platform.startswith("win"):
            self.after(0, lambda: self.state("zoomed"))
        self.names = model.names
        self.det = Detector(model, device, load_camera())
        self.mode = load_mode()
        self.frozen = None         # the captured frame while the Capture result is on screen
        self.report_visible = False
        self.last_report = None    # {"png": path, "pdf": path} of the newest report
        self.frozen_key = None
        self.cancel_shown = False
        self.shown_id = -1
        self.photo = None
        self.thumb = None
        self.map = None            # (scale, offset_x, offset_y) for mouse -> frame coords
        self.drag = None           # [x1, y1, x2, y2] in frame coords while dragging
        self.msg_until = 0.0

        self.grid_columnconfigure(0, weight=1)
        self.grid_columnconfigure(1, weight=0)
        self.grid_rowconfigure(0, weight=1)

        # Video area
        self.video_frame = ctk.CTkFrame(self, fg_color="#000000", corner_radius=12)
        self.video_frame.grid(row=0, column=0, sticky="nsew", padx=(14, 7), pady=(14, 7))
        self.video_frame.pack_propagate(False)
        self.video = tk.Label(self.video_frame, bg="#000000", bd=0, highlightthickness=0)
        self.video.pack(fill="both", expand=True, padx=6, pady=6)
        self.video.bind("<ButtonPress-1>", self.on_press)
        self.video.bind("<B1-Motion>", self.on_drag)
        self.video.bind("<ButtonRelease-1>", self.on_release)

        # Report view (replaces the video area while a report is open)
        self.report_box = ctk.CTkFrame(self, fg_color="#000000", corner_radius=12)
        bar_r = ctk.CTkFrame(self.report_box, fg_color=PANEL_BG, corner_radius=8)
        bar_r.pack(fill="x", padx=6, pady=(6, 0))
        ctk.CTkButton(bar_r, text="←  Back to camera   (Esc)", height=32, fg_color=ACCENT,
                      command=self.hide_report).pack(side="left", padx=8, pady=6)
        ctk.CTkButton(bar_r, text="Open reports folder", height=32, fg_color="#374151", hover_color="#4b5563",
                      command=lambda: open_folder(REPORT_DIR)).pack(side="left", padx=4, pady=6)
        self.report_scroll = ctk.CTkScrollableFrame(self.report_box, fg_color="#0b0d11", corner_radius=8)
        self.report_scroll.pack(fill="both", expand=True, padx=6, pady=6)
        self.report_img = tk.Label(self.report_scroll, bg="#0b0d11", bd=0, highlightthickness=0)
        self.report_img.pack(pady=4)
        self.report_photo = None

        # Side panel
        side = ctk.CTkScrollableFrame(self, width=300, fg_color=PANEL_BG, corner_radius=12)
        side.grid(row=0, column=1, sticky="ns", padx=(7, 14), pady=(14, 7))
        self.side = side
        self.build_panel(side, device_name)

        # Status bar
        bar = ctk.CTkFrame(self, fg_color=PANEL_BG, corner_radius=8, height=32)
        bar.grid(row=1, column=0, columnspan=2, sticky="ew", padx=14, pady=(0, 12))
        self.bar_left = ctk.CTkLabel(bar, text="", text_color=MUTED, font=ctk.CTkFont(size=12))
        self.bar_left.pack(side="left", padx=12, pady=4)
        self.bar_right = ctk.CTkLabel(bar, text="", text_color=MUTED, font=ctk.CTkFont(size=12))
        self.bar_right.pack(side="right", padx=12, pady=4)

        self.bind("<Escape>", lambda e: self.hide_report())
        for k in ("p", "P"):
            self.bind("<KeyPress-%s>" % k, lambda e: self.key_capture())
        for k in ("s", "S"):
            self.bind("<KeyPress-%s>" % k, lambda e: self.key_save())
        for k in ("r", "R"):
            self.bind("<KeyPress-%s>" % k, lambda e: self.key_retake())
        for k in ("v", "V"):
            self.bind("<KeyPress-%s>" % k, lambda e: self.key_record())
        for k in ("q", "Q"):
            self.bind("<KeyPress-%s>" % k, lambda e: self.key_quit())
        self.protocol("WM_DELETE_WINDOW", self.on_close)

        self.det.start()
        self.after(15, self.tick)

    # ----- panel -----
    def card(self, parent):
        c = ctk.CTkFrame(parent, fg_color=CARD_BG, corner_radius=10)
        c.pack(fill="x", padx=8, pady=6)
        return c

    def build_panel(self, side, device_name):
        ctk.CTkLabel(side, text="ForgeInspect", font=ctk.CTkFont(size=24, weight="bold")).pack(anchor="w", padx=12, pady=(10, 0))
        ctk.CTkLabel(side, text="Steel Surface Defect Inspection", text_color=MUTED,
                     font=ctk.CTkFont(size=12)).pack(anchor="w", padx=12)

        c = self.card(side)
        self.pill = ctk.CTkLabel(c, text="●  STARTING", text_color=MUTED, font=ctk.CTkFont(size=13, weight="bold"))
        self.pill.pack(anchor="w", padx=12, pady=(8, 0))
        ctk.CTkLabel(c, text="Model: " + MODEL_LABEL, text_color=MUTED, font=ctk.CTkFont(size=12)).pack(anchor="w", padx=12)
        ctk.CTkLabel(c, text="Device: " + device_name, text_color=MUTED, font=ctk.CTkFont(size=12),
                     wraplength=260, justify="left").pack(anchor="w", padx=12, pady=(0, 8))

        c = self.card(side)
        ctk.CTkLabel(c, text="MODE", text_color=MUTED, font=ctk.CTkFont(size=12, weight="bold")).pack(anchor="w", padx=12, pady=(8, 2))
        self.mode_btn = ctk.CTkSegmentedButton(c, values=MODES, command=self.on_mode_pick)
        self.mode_btn.set(self.mode)
        self.mode_btn.pack(fill="x", padx=12, pady=(2, 10))

        c = self.card(side)
        ctk.CTkLabel(c, text="CAMERA", text_color=MUTED, font=ctk.CTkFont(size=12, weight="bold")).pack(anchor="w", padx=12, pady=(8, 2))
        self.cam_menu = ctk.CTkOptionMenu(c, values=["Camera %d" % i for i in CAM_CHOICES], command=self.on_camera_pick,
                                          fg_color="#374151", button_color="#4b5563", button_hover_color="#6b7280")
        self.cam_menu.set("Camera %d" % self.det.cam_index)
        self.cam_menu.pack(fill="x", padx=12, pady=(2, 2))
        ctk.CTkLabel(c, text="Locked while recording, analyzing or holding a capture", text_color=MUTED,
                     font=ctk.CTkFont(size=11), wraplength=260, justify="left").pack(anchor="w", padx=12, pady=(0, 8))

        c = self.card(side)
        self.defects_title = ctk.CTkLabel(c, text="DEFECTS IN VIEW", text_color=MUTED, font=ctk.CTkFont(size=12, weight="bold"))
        self.defects_title.pack(anchor="w", padx=12, pady=(8, 0))
        self.total = ctk.CTkLabel(c, text="0", font=ctk.CTkFont(size=38, weight="bold"), height=44)
        self.total.pack(anchor="w", padx=12)
        self.class_counts = {}
        for cid in sorted(self.names):
            row = ctk.CTkFrame(c, fg_color="transparent")
            row.pack(fill="x", padx=12, pady=1)
            ctk.CTkLabel(row, text="●", text_color=hex_color(cid), font=ctk.CTkFont(size=16)).pack(side="left")
            ctk.CTkLabel(row, text=" " + pretty(self.names[cid]), font=ctk.CTkFont(size=13)).pack(side="left")
            lbl = ctk.CTkLabel(row, text="0", font=ctk.CTkFont(size=13, weight="bold"))
            lbl.pack(side="right")
            self.class_counts[cid] = lbl
        self.filtered = ctk.CTkLabel(c, text="Noise filtered: 0", text_color=MUTED, font=ctk.CTkFont(size=12))
        self.filtered.pack(anchor="w", padx=12, pady=(4, 0))
        ctk.CTkLabel(c, text="Model detections - unverified", text_color=MUTED,
                     font=ctk.CTkFont(size=11)).pack(anchor="w", padx=12, pady=(0, 8))

        self.build_mode_panels(side)

        c = self.card(side)
        ctk.CTkLabel(c, text="NOISE FILTERS", text_color=MUTED, font=ctk.CTkFont(size=12, weight="bold")).pack(anchor="w", padx=12, pady=(8, 2))
        self.sw_boxes = self.switch(c, "Show boxes", True)
        self.sw_zone = self.switch(c, "Inspection zone", True)
        self.sw_size = self.switch(c, "Size limit (40%)", True)
        self.sw_steady = self.switch(c, "Steady check (3 frames)", True)
        ctk.CTkLabel(c, text="Drag on the video to set the zone", text_color=MUTED,
                     font=ctk.CTkFont(size=11)).pack(anchor="w", padx=12, pady=(4, 0))
        ctk.CTkButton(c, text="Reset zone", height=28, fg_color="#374151", hover_color="#4b5563",
                      command=self.reset_zone).pack(fill="x", padx=12, pady=(4, 10))

        c = self.card(side)
        ctk.CTkLabel(c, text="LAST CAPTURE", text_color=MUTED, font=ctk.CTkFont(size=12, weight="bold")).pack(anchor="w", padx=12, pady=(8, 4))
        self.thumb_lbl = ctk.CTkLabel(c, text="No capture yet", text_color=MUTED, width=256, height=120,
                                      fg_color="#111318", corner_radius=6)
        self.thumb_lbl.pack(padx=12)
        row = ctk.CTkFrame(c, fg_color="transparent")
        row.pack(fill="x", padx=12, pady=(6, 12))
        ctk.CTkButton(row, text="Demo captures", height=28, fg_color="#374151", hover_color="#4b5563",
                      command=lambda: open_folder(DEMO_DIR)).pack(side="left", expand=True, fill="x", padx=(0, 3))
        ctk.CTkButton(row, text="Training data", height=28, fg_color="#374151", hover_color="#4b5563",
                      command=lambda: open_folder("real_data")).pack(side="left", expand=True, fill="x", padx=(3, 0))

        self.show_mode()

    def build_mode_panels(self, side):
        box = ctk.CTkFrame(side, fg_color="transparent")
        box.pack(fill="x")
        self.panels = {}
        small = ctk.CTkFont(size=12)
        title = ctk.CTkFont(size=12, weight="bold")
        big = ctk.CTkFont(size=14, weight="bold")

        # --- Capture ---
        p = ctk.CTkFrame(box, fg_color=CARD_BG, corner_radius=10)
        self.panels["Capture"] = p
        self.cap_btn = ctk.CTkButton(p, text="Capture   (P)", height=40, fg_color=ACCENT, font=big, command=self.do_capture)
        self.cap_btn.pack(fill="x", padx=12, pady=(12, 6))
        self.cap_result = ctk.CTkLabel(p, text=CAP_HINT, text_color=MUTED, font=small, wraplength=250, justify="left")
        self.cap_result.pack(anchor="w", padx=12, pady=(0, 10))
        self.cap_slot = ctk.CTkFrame(p, fg_color="transparent")         # holds Save/Retake or Open report
        self.cap_slot.pack(fill="x")
        self.cap_actions = ctk.CTkFrame(self.cap_slot, fg_color="transparent")   # shown only while a capture is on screen
        self.save_btn = ctk.CTkButton(self.cap_actions, text="Save   (S)", height=36, fg_color="#15803d",
                                      hover_color="#16a34a", font=big, command=self.save_capture)
        self.save_btn.pack(side="left", expand=True, fill="x", padx=(0, 3))
        self.retake_btn = ctk.CTkButton(self.cap_actions, text="Retake   (R)", height=36, fg_color="#374151",
                                        hover_color="#4b5563", font=big, command=self.retake)
        self.retake_btn.pack(side="left", expand=True, fill="x", padx=(3, 0))
        self.report_btn = ctk.CTkButton(self.cap_slot, text="Open report", height=36, fg_color="#7c3aed",
                                        hover_color="#8b5cf6", font=big, command=self.open_last_report)   # shown after a saved capture with defects
        ctk.CTkLabel(p, text="REPORT DETAILS (optional)", text_color=MUTED, font=title).pack(anchor="w", padx=12, pady=(10, 2))
        meta = load_meta()
        self.meta_entries = {}
        for key, ph in (("sample_id", "Sample ID"), ("steel_grade", "Steel grade (type it in)"), ("inspector", "Inspector")):
            e = ctk.CTkEntry(p, placeholder_text=ph, height=30)
            e.pack(fill="x", padx=12, pady=2)
            if meta.get(key):
                e.insert(0, meta[key])
            e.bind("<Return>", lambda ev: self.focus_set())
            self.meta_entries[key] = e
        ctk.CTkLabel(p, text="Press Enter or click the picture after typing", text_color=MUTED,
                     font=ctk.CTkFont(size=11)).pack(anchor="w", padx=12, pady=(2, 10))

        # --- Video ---
        p = ctk.CTkFrame(box, fg_color=CARD_BG, corner_radius=10)
        self.panels["Video"] = p
        ctk.CTkLabel(p, text="RECORD", text_color=MUTED, font=title).pack(anchor="w", padx=12, pady=(10, 0))
        self.rec_btn = ctk.CTkButton(p, text="●  Start Recording   (V)", height=40, fg_color="#374151",
                                     hover_color="#4b5563", font=big, command=self.toggle_record)
        self.rec_btn.pack(fill="x", padx=12, pady=(6, 4))
        self.rec_lbl = ctk.CTkLabel(p, text="", text_color=BAD, font=ctk.CTkFont(size=13, weight="bold"))
        self.rec_lbl.pack(pady=(0, 4))
        ctk.CTkLabel(p, text="ANALYZE A VIDEO FILE", text_color=MUTED, font=title).pack(anchor="w", padx=12, pady=(6, 0))
        self.an_btn = ctk.CTkButton(p, text="Choose video file...", height=36, fg_color=ACCENT, font=big, command=self.on_analyze)
        self.an_btn.pack(fill="x", padx=12, pady=(6, 4))
        self.an_cancel = ctk.CTkButton(p, text="Cancel analysis", height=30, fg_color="#b91c1c",
                                       hover_color="#dc2626", command=self.on_cancel)    # packed only while analyzing
        self.an_lbl = ctk.CTkLabel(p, text="", text_color=MUTED, font=small, wraplength=250, justify="left")
        self.an_lbl.pack(anchor="w", padx=12)
        self.an_result = ctk.CTkLabel(p, text="", font=small, wraplength=250, justify="left")
        self.an_result.pack(anchor="w", padx=12, pady=(0, 10))

        # --- Live ---
        p = ctk.CTkFrame(box, fg_color=CARD_BG, corner_radius=10)
        self.panels["Live"] = p
        ctk.CTkLabel(p, text="Live detection: boxes update continuously.\nNothing is saved in this mode.",
                     text_color=MUTED, font=small, justify="left").pack(anchor="w", padx=12, pady=(12, 6))
        gate = ctk.CTkSwitch(p, text="Steel plate gate (always on)", state="disabled")
        gate.pack(anchor="w", padx=12, pady=(0, 12))

    def show_mode(self):
        for p in self.panels.values():
            p.pack_forget()
        self.panels[self.mode].pack(fill="x", padx=8, pady=6)
        self.update_capture_ui()

    def switch(self, parent, text, on):
        sw = ctk.CTkSwitch(parent, text=text, command=self.apply_switches, progress_color=ACCENT)
        if on:
            sw.select()
        sw.pack(anchor="w", padx=12, pady=3)
        return sw

    def apply_switches(self):
        with self.det.lock:
            self.det.show_boxes = bool(self.sw_boxes.get())
            self.det.use_zone = bool(self.sw_zone.get())
            self.det.use_size = bool(self.sw_size.get())
            self.det.use_steady = bool(self.sw_steady.get())
            self.det.history.clear()

    # ----- shared rules -----
    def busy_reason(self):
        """Why mode / camera changes are blocked right now (None = free)."""
        with self.det.lock:
            rec = self.det.recording or self.det.rec_request == "start"
            job = self.det.job_active or self.det.job_request is not None
        if rec:
            return "Stop recording first"
        if job:
            return "Cancel the video analysis first"
        if self.frozen is not None:
            return "Save or Retake the capture first"
        return None

    def notify(self, text, color=GOOD):
        self.bar_right.configure(text=text, text_color=color)
        self.msg_until = time.time() + 3.0

    # ----- mode -----
    def on_mode_pick(self, choice):
        if choice == self.mode:
            return
        reason = self.busy_reason()
        if reason:
            self.mode_btn.set(self.mode)
            self.notify(reason + " before switching mode", BAD)
            return
        self.mode = choice
        save_mode(choice)
        self.drag = None
        self.show_mode()
        self.notify("Mode: " + choice)

    def typing(self):
        """True while the cursor is in a text box: letters must not trigger P / S / R / V / Q."""
        try:
            w = self.focus_get()
            return w is not None and w.winfo_class() in ("Entry", "Text", "TEntry")
        except Exception:
            return False

    def key_quit(self):
        if not self.typing():
            self.on_close()

    def key_capture(self):
        if self.typing():
            return
        if self.mode == "Capture":
            self.do_capture()
        else:
            self.notify("P works in Capture mode", BAD)

    def key_save(self):
        if not self.typing() and self.mode == "Capture" and self.frozen is not None and not self.report_visible:
            self.save_capture()

    def key_retake(self):
        if not self.typing() and self.mode == "Capture" and self.frozen is not None and not self.report_visible:
            self.retake()

    def key_record(self):
        if self.typing():
            return
        if self.mode == "Video":
            self.toggle_record()
        else:
            self.notify("V works in Video mode", BAD)

    # ----- capture mode -----
    def update_capture_ui(self):
        if self.frozen is not None:
            self.cap_result.configure(text=capture_summary(self.frozen["dets"], self.names) + "\nModel detections, unverified.",
                                      text_color=GOOD if self.frozen["dets"] else MUTED)
            self.cap_btn.configure(state="disabled")
            self.cap_actions.pack(fill="x", padx=12, pady=(0, 12))
        else:
            self.cap_result.configure(text=CAP_HINT, text_color=MUTED)
            self.cap_btn.configure(state="normal")
            self.cap_actions.pack_forget()

    def do_capture(self):
        if not GATE.present:
            self.notify("No steel plate - insert a steel plate first", BAD)
            return
        if self.mode != "Capture":
            self.notify("Switch to Capture mode first", BAD)
            return
        if self.report_visible:
            self.notify("Close the report first (Esc)", BAD)
            return
        if self.frozen is not None:
            self.notify("Save or Retake the current capture first", BAD)
            return
        with self.det.lock:
            data, ok, job = self.det.latest, self.det.cam_ok, self.det.job_active
        if job or not ok or data is None:
            self.notify("No camera frame yet", BAD)
            return
        self.frozen = data           # exactly what was on screen at this moment
        self.frozen_key = None
        self.drag = None
        self.last_report = None
        self.report_btn.pack_forget()
        self.update_capture_ui()

    def save_capture(self):
        if self.frozen is None:
            self.notify("Nothing captured yet", BAD)
            return
        data = self.frozen
        name = timestamp()
        clean_path = os.path.join(CLEAN_IMG_DIR, name + ".jpg")
        ok1 = cv2.imwrite(clean_path, data["clean"])
        ok2 = cv2.imwrite(os.path.join(DEMO_DIR, name + "-boxes.jpg"), data["view"])
        if not (ok1 and ok2):
            self.notify("Capture could not be saved", BAD)
            return
        try:
            counts = {c: 0 for c in self.names}
            for d in data["dets"]:
                counts[d[4]] = counts.get(d[4], 0) + 1
            new = not os.path.exists(LOG_FILE)
            with open(LOG_FILE, "a", newline="") as f:
                w = csv.writer(f)
                if new:
                    w.writerow(["time", "camera", "total"] + [self.names[c] for c in sorted(self.names)])
                w.writerow([name, data.get("cam", ""), len(data["dets"])] + [counts[c] for c in sorted(self.names)])
        except Exception:
            pass
        rgb = cv2.cvtColor(data["view"], cv2.COLOR_BGR2RGB)
        img = Image.fromarray(rgb)
        img.thumbnail((256, 192))
        self.thumb = ctk.CTkImage(light_image=img, dark_image=img, size=img.size)
        self.thumb_lbl.configure(image=self.thumb, text="")
        report_note = ""
        if data["dets"]:
            try:
                self.make_report(data, name)
                report_note = "  -  report ready"
            except Exception as e:
                self.last_report = None
                report_note = "  -  report failed: " + str(e)[:50]
        self.frozen = None
        self.shown_id = -1
        self.update_capture_ui()
        if self.last_report is not None:
            self.report_btn.pack(fill="x", padx=12, pady=(0, 12))
        self.notify("Capture saved" + report_note, BAD if "failed" in report_note else GOOD)

    def read_meta(self):
        vals = {}
        for k, e in self.meta_entries.items():
            vals[k] = e.get().strip()
        save_meta(vals)
        return {k: (v if v else "-") for k, v in vals.items()}

    def make_report(self, data, name):
        meta = self.read_meta()
        img = build_report(data, self.names, meta, name, MODEL_LABEL, CONF)
        os.makedirs(REPORT_DIR, exist_ok=True)
        png = os.path.join(REPORT_DIR, name + "-report.png")
        pdf = os.path.join(REPORT_DIR, name + "-report.pdf")
        img.save(png)
        img.save(pdf, "PDF", resolution=110.0)
        self.last_report = {"png": png, "pdf": pdf}

    def open_last_report(self):
        if self.last_report is None:
            self.notify("No report yet", BAD)
            return
        self.show_report(self.last_report["png"])

    def show_report(self, png_path):
        try:
            img = Image.open(png_path)
            img.load()
        except Exception as e:
            self.notify("Could not open the report: " + str(e)[:40], BAD)
            return
        avail = max(400, self.video_frame.winfo_width() - 60)
        s = min(1.0, avail / float(img.width))
        if s < 1.0:
            img = img.resize((int(img.width * s), int(img.height * s)), Image.LANCZOS)
        self.report_photo = ImageTk.PhotoImage(img)
        self.report_img.configure(image=self.report_photo)
        self.video_frame.grid_remove()
        self.report_box.grid(row=0, column=0, sticky="nsew", padx=(14, 7), pady=(14, 7))
        self.report_visible = True

    def hide_report(self):
        if not self.report_visible:
            return
        self.report_box.grid_remove()
        self.video_frame.grid()
        self.report_visible = False
        self.shown_id = -1

    def retake(self):
        self.frozen = None
        self.shown_id = -1
        self.update_capture_ui()
        self.notify("Live view resumed")

    # ----- other actions -----
    def on_camera_pick(self, choice):
        idx = int(choice.split()[-1])
        blocked = None
        with self.det.lock:
            current = self.det.cam_request if self.det.cam_request is not None else self.det.cam_index
            if idx == current:
                return
            if self.det.recording or self.det.rec_request == "start":
                blocked = "Stop recording before switching camera"
            elif self.det.job_active or self.det.job_request is not None:
                blocked = "Cancel the video analysis before switching camera"
            elif self.frozen is not None:
                blocked = "Save or Retake the capture before switching camera"
            else:
                self.det.cam_request = idx
        if blocked:
            self.cam_menu.set("Camera %d" % self.det.cam_index)
            self.notify(blocked, BAD)
            return
        self.drag = None
        save_camera(idx)
        self.notify("Switching to Camera %d" % idx)

    def toggle_record(self):
        msg = None
        with self.det.lock:
            if self.det.recording:
                self.det.rec_request = "stop"
            elif self.det.job_active or self.det.job_request is not None:
                msg = "Cancel the video analysis before recording"
            elif not self.det.cam_ok or self.det.cam_request is not None:
                msg = "Camera not ready - recording not started"     # never queue a recording that starts later by surprise
            else:
                self.det.rec_request = "start"
        if msg:
            self.notify(msg, BAD)

    def on_analyze(self):
        if self.mode != "Video":
            return
        reason = self.busy_reason()
        if reason:
            self.notify(reason, BAD)
            return
        start_dir = CLEAN_VID_DIR if os.path.isdir(CLEAN_VID_DIR) else "."
        path = filedialog.askopenfilename(title="Choose a video to analyze", initialdir=start_dir,
                                          filetypes=[("Video files", "*.mp4 *.avi *.mov *.mkv"), ("All files", "*.*")])
        if not path:
            return
        if "boxes" in os.path.basename(path).lower():
            self.notify("That copy already has boxes drawn on it - choose the clean video", BAD)
            return
        blocked = False
        with self.det.lock:
            if self.det.recording or self.det.job_active or self.det.job_request is not None:
                blocked = True
            else:
                self.det.job_cancel = False
                self.det.job_request = path
        if blocked:
            self.notify("Busy - try again in a moment", BAD)
            return
        self.an_result.configure(text="")
        self.notify("Analyzing " + os.path.basename(path))

    def on_cancel(self):
        self.det.job_cancel = True

    def reset_zone(self):
        with self.det.lock:
            if self.det.latest is not None:
                w, h = self.det.latest["size"]
                self.det.zone = default_zone(w, h)
                save_zone(self.det.zone, self.det.cam_index)
                self.det.history.clear()

    # ----- zone drawing -----
    def to_frame(self, ex, ey):
        if self.map is None or self.det.latest is None:
            return None
        s, ox, oy = self.map
        w, h = self.det.latest["size"]
        x = int(round((ex - ox) / s))
        y = int(round((ey - oy) / s))
        return max(0, min(w, x)), max(0, min(h, y))

    def zone_locked(self):
        return self.frozen is not None or self.det.job_active

    def on_press(self, e):
        if self.zone_locked():
            return
        p = self.to_frame(e.x, e.y)
        if p:
            self.drag = [p[0], p[1], p[0], p[1]]

    def on_drag(self, e):
        if self.zone_locked():
            return
        p = self.to_frame(e.x, e.y)
        if p and self.drag:
            self.drag[2], self.drag[3] = p

    def on_release(self, e):
        if not self.drag:
            return
        x1, x2 = sorted((self.drag[0], self.drag[2]))
        y1, y2 = sorted((self.drag[1], self.drag[3]))
        self.drag = None
        if x2 - x1 < 40 or y2 - y1 < 40 or self.zone_locked():
            return
        with self.det.lock:
            self.det.zone = [x1, y1, x2, y2]
            self.det.use_zone = True
            self.det.history.clear()
            cam = self.det.cam_index
        self.sw_zone.select()
        save_zone([x1, y1, x2, y2], cam)
        self.notify("Inspection zone set")

    # ----- frame loop -----
    def update_counts(self, data, title):
        counts = {c: 0 for c in self.names}
        for d in data["dets"]:
            counts[d[4]] = counts.get(d[4], 0) + 1
        self.defects_title.configure(text=title)
        self.total.configure(text=str(len(data["dets"])))
        for c, lbl in self.class_counts.items():
            lbl.configure(text=str(counts[c]))
        self.filtered.configure(text="Raw: %d   ·   Noise filtered: %d" % (data["raw"], data["raw"] - len(data["dets"])))

    def tick(self):
        det = self.det
        with det.lock:
            data, fid = det.latest, det.frame_id
            recording, rec_start = det.recording, det.rec_start
            msg, det.message = det.message, None
            summary, det.job_summary = det.job_summary, None
            job_active, job_pct, job_frames, job_name = det.job_active, det.job_pct, det.job_frames, det.job_name
            fps = det.fps

        if msg:
            self.notify(*msg)
        if summary:
            self.an_result.configure(text=summary)
        if time.time() > self.msg_until:
            self.bar_right.configure(text="")

        if job_active:
            self.pill.configure(text="●  ANALYZING %d%%" % int(job_pct), text_color=ACCENT)
        elif det.cam_ok:
            self.pill.configure(text="●  LIVE", text_color=GOOD)
        else:
            self.pill.configure(text="●  " + det.status.upper(), text_color=BAD if "not found" in det.status or "lost" in det.status or "error" in det.status.lower() else MUTED)

        if job_active:
            self.an_btn.configure(state="disabled")
            if not self.cancel_shown:
                self.an_cancel.pack(after=self.an_btn, fill="x", padx=12, pady=(0, 4))
                self.cancel_shown = True
            self.an_lbl.configure(text="Analyzing %s ... %d%%  (%d frames)" % (job_name, int(job_pct), job_frames))
        else:
            self.an_btn.configure(state="normal")
            if self.cancel_shown:
                self.an_cancel.pack_forget()
                self.cancel_shown = False
            self.an_lbl.configure(text="")

        if recording:
            secs = int(time.time() - rec_start)
            dot = "●" if int(time.time() * 2) % 2 == 0 else "  "
            self.rec_lbl.configure(text="%s  REC  %02d:%02d" % (dot, secs // 60, secs % 60))
            self.rec_btn.configure(text="■  Stop Recording   (V)", fg_color="#b91c1c", hover_color="#dc2626")
        else:
            self.rec_lbl.configure(text="")
            self.rec_btn.configure(text="●  Start Recording   (V)", fg_color="#374151", hover_color="#4b5563")

        if self.report_visible:
            pass
        elif self.frozen is not None:
            key = (id(self.frozen), self.video.winfo_width(), self.video.winfo_height())
            if key != self.frozen_key:
                self.frozen_key = key
                self.show_frame(self.frozen, banner="CAPTURED  -  Save (S) or Retake (R)")
                self.update_counts(self.frozen, "DEFECTS IN CAPTURE")
        elif data is not None and (fid != self.shown_id or self.drag):
            self.shown_id = fid
            self.show_frame(data)
            self.update_counts(data, "DEFECTS IN VIEW")
            w, h = data["size"]
            if data.get("file"):
                self.bar_left.configure(text="Analyzing file: %s   ·   %dx%d" % (data["file"], w, h))
            else:
                self.bar_left.configure(text="Camera %d   ·   %.0f FPS   ·   %dx%d   ·   conf %.2f" % (data["cam"], fps, w, h, CONF))

        self.after(15, self.tick)

    def show_frame(self, data, banner=None):
        # Redraw at screen size so boxes and labels stay sharp
        lw, lh = self.video.winfo_width(), self.video.winfo_height()
        if lw < 10 or lh < 10:
            return
        h, w = data["clean"].shape[:2]
        s = min(lw / w, lh / h)
        dw, dh = max(1, int(w * s)), max(1, int(h * s))
        self.map = (s, (lw - dw) / 2.0, (lh - dh) / 2.0)
        img = cv2.resize(data["clean"], (dw, dh), interpolation=cv2.INTER_LINEAR)
        sc = lambda v: int(round(v * s))
        dets = [(sc(a), sc(b), sc(c), sc(d), k) for (a, b, c, d, k) in data["dets"]]
        zone = [sc(v) for v in data["zone"]] if data["zone"] is not None else None
        img = render(img, dets, zone, data["show"], self.names)
        if not (banner or "").startswith("CAPTURED"):
            state = "normal" if GATE.present else "disabled"
            if self.cap_btn.cget("state") != state:
                self.cap_btn.configure(state=state)
            if not GATE.present:
                banner = None
                msg = "!!! NO STEEL PLATE - PLEASE INSERT A STEEL PLATE !!!"
                (tw, th), _ = cv2.getTextSize(msg, FONT, 1.0, 2)
                scale = min(0.8, (img.shape[1] - 20) / tw)
                cv2.rectangle(img, (0, 0), (img.shape[1], 44), (0, 0, 200), -1)
                cv2.putText(img, msg, (10, 30), FONT, scale, (255, 255, 255), 2, cv2.LINE_AA)
        if banner:
            cv2.rectangle(img, (0, 0), (img.shape[1], 30), (30, 30, 30), -1)
            cv2.putText(img, banner, (10, 21), FONT, 0.6, (255, 255, 255), 1, cv2.LINE_AA)
        if self.drag:
            x1, y1, x2, y2 = [sc(v) for v in self.drag]
            cv2.rectangle(img, (x1, y1), (x2, y2), (255, 200, 60), 2, cv2.LINE_AA)
        img = Image.fromarray(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
        self.photo = ImageTk.PhotoImage(img)
        self.video.configure(image=self.photo)

    def on_close(self):
        self.det.job_cancel = True
        self.det.stop()
        self.det.join(timeout=3)
        self.destroy()


def main():
    if not os.path.exists(MODEL_PATH):
        print("Model not found:", MODEL_PATH)
        return
    if torch.cuda.is_available():
        gpu = torch.cuda.get_device_name(0).replace("NVIDIA ", "").replace("GeForce ", "").replace(" Laptop GPU", "")
        device, device_name = 0, "GPU · " + gpu
    else:
        device, device_name = "cpu", "CPU (no GPU found)"
    print("Loading", MODEL_PATH, "on", device_name)
    model = YOLO(MODEL_PATH)
    ctk.set_appearance_mode("dark")
    ctk.set_default_color_theme("blue")
    app = App(model, device, device_name)
    app.mainloop()


if __name__ == "__main__":
    main()
