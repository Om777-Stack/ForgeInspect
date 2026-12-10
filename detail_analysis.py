"""Detailed analysis of one captured frame. This module contains no UI code.

Two detectors work on the same frame and check each other.
  AI : the YOLO model runs 12 passes at low confidence: 4 versions of the picture (original,
       contrast-enhanced, brighter, darker) on the full frame, plus 4 overlapping tiles of the
       original and the contrast-enhanced version. The passes merge into one box per defect.
       A box seen in 3 or more passes, or with confidence of 0.30 or higher, is "sure".
       Every other box is "possible".
  CV : image filters that need no training.
       Pits: small dark blobs (black-hat filter).
       Scratches: long thin bright or dark lines (line-opening filter).
       Patches: warm-coloured stains such as rust or brown, found by colour and drawn as one
       big block. Grey patches stay with the AI, because a filter cannot tell them from
       reflections of light.
       Every CV box is a candidate.
A CV box that overlaps an AI box of the same class becomes "AI+CV".

No box has been checked against ground truth.
"""
import csv
import json
import os
import time

import cv2
import numpy as np

# ---- AI settings ----
AI_CONF_LOW = 0.08        # keep weak boxes from each pass; the fusion decides what they are worth
AI_CONF_SURE = 0.30       # a fused box at or above this is "sure"
AI_VOTES_SURE = 3         # ... or seen in this many different passes
MAX_BOX_FRAC = 0.40       # same size limit as the live app
FUSE_IOU = 0.40

# ---- CV settings (tuned on ONE webcam screenshot; raise SENS to find more, lower to find less) ----
SENS = 1.0
PIT_KERNEL = 21           # black-hat kernel: must be larger than the biggest pit
PIT_FLOOR = 28            # minimum darkness contrast (0-255) for a pit
PIT_AREA = (24, 900)
PIT_MIN_SIDE = 5     # pixels
PIT_MAX = 150
SCR_LEN = 21              # line kernel length (px)
SCR_FLOOR = 10            # minimum line contrast (0-255)
SCR_MIN_LEN = 30          # px
SCR_MIN_RATIO = 4.0       # length / width
SCR_MAX = 40
STAIN_SAT = 70            # warm-coloured (rust / brown / oil) stain: minimum colour saturation (0-255)
STAIN_MIN_FRAC = 0.015    # smallest stain = 1.5% of the inspected area -> drawn as ONE big block
STAIN_MAX = 3

HEX = ["#ff3b3b", "#ff9f1a", "#2ee66b", "#1ad1ff", "#ffe11a", "#ff4fd8"]
FONT = cv2.FONT_HERSHEY_SIMPLEX
PIT_COLOR = (0, 0, 190)   # BGR, dark red: pit boxes only


def _bgr(h):
    h = h.lstrip("#")
    return (int(h[4:6], 16), int(h[2:4], 16), int(h[0:2], 16))


def _iou(a, b):
    iw = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    ih = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = iw * ih
    ua = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / ua if ua > 0 else 0.0


def _centre_in(a, b):
    cx, cy = (a[0] + a[2]) / 2.0, (a[1] + a[3]) / 2.0
    return b[0] <= cx <= b[2] and b[1] <= cy <= b[3]


def _robust_sigma(x):
    med = float(np.median(x))
    return med, 1.4826 * float(np.median(np.abs(x - med)))


# =============================== AI passes ===============================
def _variants(roi):
    out = [("orig", roi)]
    l, a, b = cv2.split(cv2.cvtColor(roi, cv2.COLOR_BGR2LAB))
    l = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8)).apply(l)
    out.append(("clahe", cv2.cvtColor(cv2.merge([l, a, b]), cv2.COLOR_LAB2BGR)))
    for name, g in (("bright", 0.55), ("dark", 1.7)):
        lut = np.array([255.0 * (i / 255.0) ** g for i in range(256)], np.uint8)
        out.append((name, cv2.LUT(roi, lut)))
    return out


def _tiles(w, h):
    tw, th = int(w * 0.6), int(h * 0.6)
    return [(x, y, tw, th) for y in (0, h - th) for x in (0, w - tw)]


def _predict(model, img, long_side, device, ox, oy, pid, raw):
    s = min(3.0, long_side / float(max(img.shape[:2])))
    if abs(s - 1.0) > 0.01:
        img = cv2.resize(img, None, fx=s, fy=s, interpolation=cv2.INTER_CUBIC)
    imgsz = int(32 * np.ceil(max(img.shape[:2]) / 32.0))
    res = model.predict(img, imgsz=imgsz, conf=AI_CONF_LOW, iou=0.5, device=device, verbose=False)[0]
    for b in res.boxes:
        x1, y1, x2, y2 = [float(v) for v in b.xyxy[0]]
        raw.append((x1 / s + ox, y1 / s + oy, x2 / s + ox, y2 / s + oy, int(b.cls[0]), float(b.conf[0]), pid))


def run_ai(model, device, roi, ox, oy):
    raw, errors, total = [], 0, 0
    h, w = roi.shape[:2]
    for vname, img in _variants(roi):
        total += 1
        try:
            _predict(model, img, 960, device, ox, oy, vname + "-full", raw)
        except Exception:
            errors += 1
        if vname in ("orig", "clahe"):
            for k, (x, y, tw, th) in enumerate(_tiles(w, h)):
                total += 1
                try:
                    _predict(model, img[y:y + th, x:x + tw], 640, device, ox + x, oy + y, "%s-t%d" % (vname, k), raw)
                except Exception:
                    errors += 1
    return raw, errors, total


def fuse(raw, names, roi_box):
    """Group boxes of one class that overlap; box = confidence-weighted mean, conf = best, votes = passes."""
    x1, y1, x2, y2 = roi_box
    roi_area = (x2 - x1) * (y2 - y1)
    clusters = []   # each: {"cls", "lead", "members"}
    for r in sorted(raw, key=lambda r: -r[5]):
        box = r[:4]
        for c in clusters:
            if c["cls"] == r[4] and _iou(c["lead"], box) >= FUSE_IOU:
                c["members"].append(r)
                break
        else:
            clusters.append({"cls": r[4], "lead": box, "members": [r]})
    out = []
    for c in clusters:
        m = c["members"]
        wsum = sum(r[5] for r in m)
        bx = [sum(r[i] * r[5] for r in m) / wsum for i in range(4)]
        bx = [int(round(v)) for v in bx]
        if (bx[2] - bx[0]) < 4 or (bx[3] - bx[1]) < 4:
            continue
        if (bx[2] - bx[0]) * (bx[3] - bx[1]) > MAX_BOX_FRAC * roi_area:
            continue
        if not _centre_in(bx, roi_box):
            continue
        conf = max(r[5] for r in m)
        votes = len(set(r[6] for r in m))
        tier = "sure" if (conf >= AI_CONF_SURE or votes >= AI_VOTES_SURE) else "possible"
        out.append({"box": tuple(bx), "cls": names.get(c["cls"], str(c["cls"])), "conf": round(conf, 3),
                    "votes": votes, "src": "AI", "tier": tier})
    return out


# =============================== classical CV ===============================
def _gray(roi):
    return cv2.GaussianBlur(cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY), (3, 3), 0)


def find_pits(roi, sens=SENS):
    g = _gray(roi)
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (PIT_KERNEL, PIT_KERNEL))
    bh = cv2.morphologyEx(g, cv2.MORPH_BLACKHAT, k).astype(np.float32)
    med, sig = _robust_sigma(bh)
    thr = max(PIT_FLOOR / sens, med + 4.0 * sig)
    m = (bh > thr).astype(np.uint8) * 255
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)))
    n, lab, st, _ = cv2.connectedComponentsWithStats(m, 8)
    H, W = g.shape
    res = []
    for i in range(1, n):
        x, y, w, h, a = [int(v) for v in st[i]]
        if not (PIT_AREA[0] <= a <= PIT_AREA[1]) or w < PIT_MIN_SIDE or h < PIT_MIN_SIDE:
            continue
        if max(w / float(h), h / float(w)) > 2.5 or a / float(w * h) < 0.35:
            continue
        if x <= 1 or y <= 1 or x + w >= W - 1 or y + h >= H - 1:
            continue
        strength = float(bh[lab == i].mean())
        res.append((strength, (x - 2, y - 2, x + w + 2, y + h + 2)))
    res.sort(key=lambda t: -t[0])
    return res[:PIT_MAX]


def _line_kernel(length, ang):
    k = np.zeros((length, length), np.uint8)
    c = length // 2
    dx, dy = np.cos(np.radians(ang)) * c, np.sin(np.radians(ang)) * c
    cv2.line(k, (int(round(c - dx)), int(round(c - dy))), (int(round(c + dx)), int(round(c + dy))), 1, 1)
    return k


_KERNELS = []


def _scratch_ridge(g):
    if not _KERNELS:
        _KERNELS.extend(_line_kernel(SCR_LEN, a) for a in np.arange(0, 180, 7.5))
    best = np.zeros_like(g)
    for k in _KERNELS:
        best = np.maximum(best, cv2.morphologyEx(g, cv2.MORPH_OPEN, k))
    disc = cv2.morphologyEx(g, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9)))
    return cv2.subtract(best, disc).astype(np.float32)


def find_scratches(roi, sens=SENS):
    g = cv2.GaussianBlur(cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY), (0, 0), 1.0)
    res = []
    for polarity, img, floor in (("bright", g, SCR_FLOOR), ("dark", 255 - g, SCR_FLOOR * 1.3)):
        ridge = _scratch_ridge(img)
        med, sig = _robust_sigma(ridge)
        thr = max(floor / sens, med + 5.0 * sig)
        m = (ridge > thr).astype(np.uint8) * 255
        m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)))
        n, lab, st, _ = cv2.connectedComponentsWithStats(m, 8)
        for i in range(1, n):
            x, y, w, h, a = [int(v) for v in st[i]]
            if a < 20:
                continue
            pts = np.column_stack(np.where(lab[y:y + h, x:x + w] == i))[:, ::-1].astype(np.float32)
            (_, _), (rw, rh), _ = cv2.minAreaRect(pts)
            long_s, short_s = max(rw, rh), max(1.0, min(rw, rh))
            if long_s < SCR_MIN_LEN or long_s / short_s < SCR_MIN_RATIO:
                continue
            vx, vy, cx, cy = [float(v) for v in cv2.fitLine(pts, cv2.DIST_L2, 0, 0.01, 0.01).ravel()]
            t = (pts[:, 0] - cx) * vx + (pts[:, 1] - cy) * vy
            line = (x + cx + vx * float(t.min()), y + cy + vy * float(t.min()), x + cx + vx * float(t.max()), y + cy + vy * float(t.max()))
            res.append((long_s * float(ridge[lab == i].mean()), (x - 3, y - 3, x + w + 3, y + h + 3), line))
    res.sort(key=lambda t: -t[0])
    return res[:SCR_MAX]


def find_stains(roi, sens=SENS):
    """Warm-hued (orange/brown/yellow) and clearly coloured region = one big block. Steel itself is grey."""
    h, s, v = cv2.split(cv2.cvtColor(cv2.GaussianBlur(roi, (0, 0), 3), cv2.COLOR_BGR2HSV))
    m = ((h >= 5) & (h <= 35) & (s >= STAIN_SAT / sens) & (v >= 50)).astype(np.uint8) * 255
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (31, 31)))
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (11, 11)))
    n, lab, st, _ = cv2.connectedComponentsWithStats(m, 8)
    H, W = m.shape
    res = []
    for i in range(1, n):
        x, y, w, hh, a = [int(v) for v in st[i]]
        if a / float(H * W) < STAIN_MIN_FRAC or a / float(w * hh) < 0.4:
            continue
        res.append((a * float(s[lab == i].mean()), (x, y, x + w, y + hh)))
    res.sort(key=lambda t: -t[0])
    return res[:STAIN_MAX]


# =============================== combine + draw ===============================
def _to_frame(box, ox, oy):
    return (box[0] + ox, box[1] + oy, box[2] + ox, box[3] + oy)


def analyze(frame, zone, model=None, device=0, names=None, sens=SENS):
    """frame = clean BGR frame, zone = [x1,y1,x2,y2] or None. Returns dict(items, errors, seconds)."""
    t0 = time.time()
    H, W = frame.shape[:2]
    if zone is None:
        zone = [0, 0, W, H]
    x1, y1, x2, y2 = [int(v) for v in zone]
    x1, y1, x2, y2 = max(0, x1), max(0, y1), min(W, x2), min(H, y2)
    roi = np.ascontiguousarray(frame[y1:y2, x1:x2])
    names = names or {0: "crazing", 1: "inclusion", 2: "patches", 3: "pitted_surface", 4: "rolled-in_scale", 5: "scratches"}
    items, errors, total = [], 0, 0
    if model is not None:
        raw, errors, total = run_ai(model, device, roi, x1, y1)
        items = fuse(raw, names, (x1, y1, x2, y2))
    cv_items = []
    for strength, b in find_pits(roi, sens):
        cv_items.append({"box": _to_frame(b, x1, y1), "cls": "pitted_surface", "conf": round(strength / 255.0, 3), "votes": 0, "src": "CV", "tier": "candidate"})
    for strength, b, ln in find_scratches(roi, sens):
        cv_items.append({"box": _to_frame(b, x1, y1), "line": (ln[0] + x1, ln[1] + y1, ln[2] + x1, ln[3] + y1), "cls": "scratches", "conf": round(min(1.0, strength / 2000.0), 3), "votes": 0, "src": "CV", "tier": "candidate"})
    for strength, b in find_stains(roi, sens):
        cv_items.append({"box": _to_frame(b, x1, y1), "cls": "patches", "conf": 0.0, "votes": 0, "src": "CV", "tier": "candidate"})
    for c in cv_items:
        match = [a for a in items if a["cls"] == c["cls"] and (_iou(a["box"], c["box"]) >= 0.2 or _centre_in(c["box"], a["box"]) or _centre_in(a["box"], c["box"]))]
        if match:
            for a in match:
                if a["src"] == "AI":
                    a["src"], a["tier"] = "AI+CV", "sure"
            continue            # the AI box already represents it
        items.append(c)
    items.sort(key=lambda d: (d["cls"], d["box"][1], d["box"][0]))
    return {"items": items, "errors": errors, "seconds": round(time.time() - t0, 2), "zone": (x1, y1, x2, y2),
            "ai_used": model is not None and errors < total}


def counts(items):
    out = {}
    for d in items:
        row = out.setdefault(d["cls"], {"AI+CV": 0, "AI sure": 0, "AI possible": 0, "CV only": 0})
        if d["src"] == "AI+CV":
            row["AI+CV"] += 1
        elif d["src"] == "AI":
            row["AI sure" if d["tier"] == "sure" else "AI possible"] += 1
        else:
            row["CV only"] += 1
    return out


def _text(img, txt, org, scale, col, thick):
    cv2.putText(img, txt, org, FONT, scale, (255, 255, 255), thick + 3, cv2.LINE_AA)   # white outline
    cv2.putText(img, txt, org, FONT, scale, col, thick, cv2.LINE_AA)


def draw(frame, result, names=None, scale=2):
    """Annotated picture: red pit boxes, pink scratch boxes, green patch block, red header with the counts."""
    names = names or {0: "crazing", 1: "inclusion", 2: "patches", 3: "pitted_surface", 4: "rolled-in_scale", 5: "scratches"}
    color = {n: _bgr(HEX[i % len(HEX)]) for i, n in names.items()}
    color["pitted_surface"] = PIT_COLOR
    img = cv2.resize(frame, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)
    H, W = frame.shape[:2]
    zx1, zy1, zx2, zy2 = result["zone"]
    if (zx1, zy1, zx2, zy2) != (0, 0, W, H):
        cv2.rectangle(img, (zx1 * scale, zy1 * scale), (zx2 * scale, zy2 * scale), (255, 255, 255), 1, cv2.LINE_AA)
    n = {"pitted_surface": 0, "scratches": 0, "patches": 0, "other": 0}
    for d in result["items"]:
        bx = [int(v * scale) for v in d["box"]]
        col = color.get(d["cls"], (255, 255, 255))
        n[d["cls"] if d["cls"] in n else "other"] += 1
        if d["cls"] == "patches":
            cv2.rectangle(img, (bx[0], bx[1]), (bx[2], bx[3]), col, 3, cv2.LINE_AA)
            _text(img, "PATCH", (bx[0] + 4, bx[1] + 20), 0.6, col, 2)
            continue
        cv2.rectangle(img, (bx[0], bx[1]), (bx[2], bx[3]), col, 2, cv2.LINE_AA)
        if d.get("line") and d["src"] == "CV":
            p = [int(v * scale) for v in d["line"]]
            cv2.line(img, (p[0], p[1]), (p[2], p[3]), (255, 255, 255), 1, cv2.LINE_AA)
        if d["cls"] not in ("pitted_surface", "scratches"):
            _text(img, d["cls"].replace("_", " "), (bx[0], max(12, bx[1] - 4)), 0.45, col, 1)
    head = "PIT CANDIDATES: %d   SCRATCH LINES: %d   PATCHES: %d" % (n["pitted_surface"], n["scratches"], n["patches"])
    if n["other"]:
        head += "   OTHER: %d" % n["other"]
    head += "  (unverified)"
    _text(img, head, (10, 26), 0.7, PIT_COLOR, 2)
    if not result["ai_used"]:
        _text(img, "AI pass off - filters only", (10, 50), 0.5, (60, 60, 60), 1)
    return img


def save(frame, result, out_dir, name, names=None):
    os.makedirs(out_dir, exist_ok=True)
    png = os.path.join(out_dir, name + "-detailed.png")
    csv_path = os.path.join(out_dir, name + "-detailed.csv")
    ok = cv2.imwrite(png, draw(frame, result, names))
    if not ok:
        raise IOError("could not write " + png)
    with open(csv_path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["class", "x1", "y1", "x2", "y2", "source", "tier", "confidence", "passes_agreeing"])
        for d in result["items"]:
            w.writerow([d["cls"], *d["box"], d["src"], d["tier"], d["conf"], d["votes"]])
    return png, csv_path


def summary_text(result):
    cnt = counts(result["items"])
    if not result["items"]:
        return "Detailed analysis: nothing found."
    parts = ["%s %d" % (n.replace("_surface", "").replace("-", " "), sum(c.values())) for n, c in sorted(cnt.items())]
    note = "" if result["ai_used"] else "  (AI pass failed - filters only)"
    if result["errors"]:
        note += "  (%d AI passes failed)" % result["errors"]
    return "Detailed: %d boxes - %s%s" % (len(result["items"]), ", ".join(parts), note)
