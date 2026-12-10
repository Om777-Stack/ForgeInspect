r"""
label_steel.py

Draw defect boxes on your steel photos and save them as YOLO label files.

Run from the project folder:
  D:\project\conda\envs\steeldefect\python.exe label_steel.py real_data\steel

It reads the photos in that folder and in its direct subfolders.
Each photo gets a .txt file next to it with the same name.
An empty .txt means "checked, no defects".
Photos come in a fixed mixed order (all folders shuffled together), so you can stop at any
point and the photos you did label are a balanced mix of your steel types and lighting.
Run it again any time: it resumes at the first photo that has no .txt yet.

Mouse:  drag = draw a box        right-click inside a box = delete it
Keys:   1-6 = pick the class     d or Space = save and go to next photo
        a = back one photo       z = undo last box
        c = clear this photo     q or Esc = save and quit
"""
import random
import sys
from pathlib import Path

import cv2
import numpy as np

IMG_EXT = {".jpg", ".jpeg", ".png", ".bmp"}
DEFAULT_CLASSES = ["crazing", "inclusion", "patches", "pitted_surface", "rolled-in_scale", "scratches"]
PALETTE = [(0, 165, 255), (255, 0, 255), (0, 255, 255), (255, 255, 0), (255, 128, 0), (0, 255, 0), (0, 0, 255), (255, 255, 255)]
WIN = "label_steel"
SCALE = 1.5          # photo is shown 1.5x bigger (640x480 -> 960x720)
HEADER = 48
FOOTER = 30
MIN_WIDTH = 900      # canvas is never narrower than this, so the text fits
MIN_LONG_SIDE = 8    # canvas pixels; a drag shorter than this is treated as a stray click
MIN_SIDE = 6         # canvas pixels; a thinner box is widened to this (thin scratches)
FONT = cv2.FONT_HERSHEY_SIMPLEX


def list_images(folder):
    """Photos directly in the folder plus photos in its direct subfolders (same rule as prepare_steel_data.py)."""
    found = [p for p in folder.iterdir() if p.is_file() and p.suffix.lower() in IMG_EXT]
    for sub in folder.iterdir():
        if sub.is_dir() and not sub.name.startswith("."):
            found.extend(p for p in sub.iterdir() if p.is_file() and p.suffix.lower() in IMG_EXT)
    return sorted(found, key=lambda p: (str(p.parent), p.name))


def read_image(path):
    data = np.fromfile(str(path), dtype=np.uint8)
    if data.size == 0:
        return None
    return cv2.imdecode(data, cv2.IMREAD_COLOR)


def load_classes():
    """Class order must match the training yaml, so read it from there when possible."""
    yml = Path("yolo_dataset") / "dataset.yaml"
    try:
        import yaml
        cfg = yaml.safe_load(yml.read_text())
        names = cfg["names"]
        if isinstance(names, dict):
            names = [names[k] for k in sorted(names)]
        return list(names), str(yml)
    except Exception:
        return list(DEFAULT_CLASSES), None


class Labeler:
    def start(self, images, classes, scale):
        self.images = images
        self.classes = classes
        self.scale = scale
        self.cur_class = classes.index("scratches") if "scratches" in classes else 0
        self.done = set(i for i, p in enumerate(images) if p.with_suffix(".txt").is_file())
        self.boxes = []
        self.dirty = False
        self.drag = None
        self.msg = ""
        self.skipped = 0
        first = 0
        for i in range(len(images)):
            if i not in self.done:
                first = i
                break
        self.load(first)

    def load(self, i):
        self.idx = i
        path = self.images[i]
        img = read_image(path)
        self.h, self.w = img.shape[:2]
        self.small = cv2.resize(img, (int(self.w * self.scale), int(self.h * self.scale)), interpolation=cv2.INTER_LINEAR)
        self.boxes = self.read_boxes(path.with_suffix(".txt"))
        self.dirty = False
        self.drag = None
        self.msg = ""

    def read_boxes(self, txt):
        boxes = []
        if not txt.is_file():
            return boxes
        for line in txt.read_text().splitlines():
            parts = line.split()
            if not parts:
                continue
            try:
                if len(parts) != 5:
                    raise ValueError("wrong number of values")
                c = int(parts[0])
                cx, cy, bw, bh = [float(v) for v in parts[1:]]
                if c < 0 or c >= len(self.classes):
                    raise ValueError("class out of range")
            except ValueError:
                self.skipped += 1
                continue
            boxes.append([c, cx - bw / 2, cy - bh / 2, cx + bw / 2, cy + bh / 2])
        return boxes

    def save(self):
        txt = self.images[self.idx].with_suffix(".txt")
        lines = []
        for c, x1, y1, x2, y2 in self.boxes:
            x1, x2 = min(max(x1, 0.0), 1.0), min(max(x2, 0.0), 1.0)
            y1, y2 = min(max(y1, 0.0), 1.0), min(max(y2, 0.0), 1.0)
            lines.append("%d %.6f %.6f %.6f %.6f" % (c, (x1 + x2) / 2, (y1 + y2) / 2, x2 - x1, y2 - y1))
        txt.write_text("\n".join(lines) + ("\n" if lines else ""))
        self.done.add(self.idx)
        self.dirty = False

    # ---------- mouse ----------
    def to_norm(self, x, y):
        sh, sw = self.small.shape[:2]
        return min(max(x / sw, 0.0), 1.0), min(max((y - HEADER) / sh, 0.0), 1.0)

    def inside(self, x, y):
        sh, sw = self.small.shape[:2]
        return 0 <= x < sw and HEADER <= y < HEADER + sh

    def mouse(self, event, x, y, flags, param):
        if event == cv2.EVENT_LBUTTONDOWN:
            if self.inside(x, y):
                self.drag = [x, y, x, y]
        elif event == cv2.EVENT_MOUSEMOVE:
            if self.drag is not None:
                self.drag[2], self.drag[3] = x, y
        elif event == cv2.EVENT_LBUTTONUP:
            if self.drag is not None:
                self.drag[2], self.drag[3] = x, y
                self.finish_box()
                self.drag = None
        elif event == cv2.EVENT_RBUTTONDOWN:
            if self.inside(x, y):
                self.delete_at(x, y)

    def finish_box(self):
        x0, y0, x1, y1 = self.drag
        if max(abs(x1 - x0), abs(y1 - y0)) < MIN_LONG_SIDE:
            return
        left, right = min(x0, x1), max(x0, x1)
        top, bottom = min(y0, y1), max(y0, y1)
        if right - left < MIN_SIDE:
            mid = (left + right) / 2.0
            left, right = mid - MIN_SIDE / 2.0, mid + MIN_SIDE / 2.0
        if bottom - top < MIN_SIDE:
            mid = (top + bottom) / 2.0
            top, bottom = mid - MIN_SIDE / 2.0, mid + MIN_SIDE / 2.0
        nx1, ny1 = self.to_norm(left, top)
        nx2, ny2 = self.to_norm(right, bottom)
        self.boxes.append([self.cur_class, nx1, ny1, nx2, ny2])
        self.dirty = True
        self.msg = ""

    def delete_at(self, x, y):
        nx, ny = self.to_norm(x, y)
        hits = [i for i, b in enumerate(self.boxes) if b[1] <= nx <= b[3] and b[2] <= ny <= b[4]]
        if not hits:
            self.msg = "no box there"
            return
        smallest = min(hits, key=lambda j: (self.boxes[j][3] - self.boxes[j][1]) * (self.boxes[j][4] - self.boxes[j][2]))
        del self.boxes[smallest]
        self.dirty = True
        self.msg = "box deleted"

    # ---------- keys ----------
    def key(self, k):
        """Returns True when the session should end."""
        if k in (ord("q"), 27):
            if self.dirty:
                self.save()
            return True
        if ord("1") <= k <= ord("9") and k - ord("1") < len(self.classes):
            self.cur_class = k - ord("1")
            self.msg = ""
        elif k in (ord("d"), 32):
            self.save()
            if self.idx + 1 < len(self.images):
                self.load(self.idx + 1)
            else:
                self.msg = "last photo saved. Press q to finish."
        elif k == ord("a"):
            if self.dirty:
                self.save()
            if self.idx > 0:
                self.load(self.idx - 1)
        elif k == ord("z"):
            if self.boxes:
                self.boxes.pop()
                self.dirty = True
        elif k == ord("c"):
            if self.boxes:
                self.boxes = []
                self.dirty = True
                self.msg = "photo cleared"
        return False

    # ---------- drawing ----------
    def color(self, c):
        return PALETTE[c % len(PALETTE)]

    def render(self):
        sh, sw = self.small.shape[:2]
        cw = max(sw, MIN_WIDTH)
        canvas = np.full((HEADER + sh + FOOTER, cw, 3), 32, np.uint8)
        canvas[HEADER:HEADER + sh, 0:sw] = self.small

        for c, x1, y1, x2, y2 in self.boxes:
            col = self.color(c)
            p1 = (int(x1 * sw), HEADER + int(y1 * sh))
            p2 = (int(x2 * sw), HEADER + int(y2 * sh))
            cv2.rectangle(canvas, p1, p2, col, 2)
            ty = max(p1[1] - 5, HEADER + 14)
            cv2.putText(canvas, self.classes[c], (p1[0], ty), FONT, 0.5, col, 1, cv2.LINE_AA)
        if self.drag is not None:
            cv2.rectangle(canvas, (self.drag[0], self.drag[1]), (self.drag[2], self.drag[3]), self.color(self.cur_class), 1)

        path = self.images[self.idx]
        info = "%d/%d   %s/%s   | photos done %d/%d | boxes here %d" % (
            self.idx + 1, len(self.images), path.parent.name, path.name, len(self.done), len(self.images), len(self.boxes))
        cv2.putText(canvas, info, (8, 18), FONT, 0.5, (230, 230, 230), 1, cv2.LINE_AA)
        cls_txt = "Class %d: %s" % (self.cur_class + 1, self.classes[self.cur_class])
        cv2.putText(canvas, cls_txt, (8, 40), FONT, 0.6, self.color(self.cur_class), 2, cv2.LINE_AA)
        x_help = 8 + cv2.getTextSize(cls_txt, FONT, 0.6, 2)[0][0] + 24
        if self.msg:
            cv2.putText(canvas, self.msg, (x_help, 40), FONT, 0.5, (0, 215, 255), 1, cv2.LINE_AA)
        elif not self.boxes:
            cv2.putText(canvas, "no boxes: d saves this photo as NO DEFECTS", (x_help, 40), FONT, 0.5, (0, 215, 255), 1, cv2.LINE_AA)
        else:
            cv2.putText(canvas, "d=next a=back z=undo c=clear right-click=delete q=quit", (x_help, 40), FONT, 0.5, (170, 170, 170), 1, cv2.LINE_AA)

        x = 8
        base = HEADER + sh + 20
        for i, name in enumerate(self.classes):
            label = "%d %s" % (i + 1, name)
            tw = cv2.getTextSize(label, FONT, 0.5, 1)[0][0]
            col = self.color(i)
            if i == self.cur_class:
                cv2.rectangle(canvas, (x - 4, base - 15), (x + tw + 4, base + 6), col, -1)
                cv2.putText(canvas, label, (x, base), FONT, 0.5, (0, 0, 0), 1, cv2.LINE_AA)
            else:
                cv2.putText(canvas, label, (x, base), FONT, 0.5, col, 1, cv2.LINE_AA)
            x += tw + 22
        return canvas


def summary(images, classes):
    totals = {}
    labeled = 0
    empty = 0
    for p in images:
        t = p.with_suffix(".txt")
        if not t.is_file():
            continue
        labeled += 1
        rows = [line.split() for line in t.read_text().splitlines() if line.strip()]
        if not rows:
            empty += 1
        for r in rows:
            try:
                totals[int(r[0])] = totals.get(int(r[0]), 0) + 1
            except (ValueError, IndexError):
                pass
    per_all = {}
    per_lab = {}
    for p in images:
        per_all[p.parent.name] = per_all.get(p.parent.name, 0) + 1
        if p.with_suffix(".txt").is_file():
            per_lab[p.parent.name] = per_lab.get(p.parent.name, 0) + 1
    print("\nPhotos with a label file: %d of %d  (%d of them have no defects)" % (labeled, len(images), empty))
    print("By folder: " + ", ".join("%s %d/%d" % (k, per_lab.get(k, 0), v) for k, v in sorted(per_all.items())))
    for i, name in enumerate(classes):
        print("  %-16s %d boxes" % (name, totals.get(i, 0)))
    if labeled < len(images):
        print("%d photos still to label. Run the same command again to continue." % (len(images) - labeled))


def main():
    if len(sys.argv) < 2:
        print("Usage: python label_steel.py <folder> [scale]")
        print("Example: python label_steel.py real_data\\steel")
        sys.exit(1)
    folder = Path(sys.argv[1])
    scale = float(sys.argv[2]) if len(sys.argv) > 2 else SCALE
    if not folder.is_dir():
        print("Folder not found:", folder)
        sys.exit(1)
    images = list_images(folder)
    if not images:
        print("No photos found in", folder)
        sys.exit(1)
    random.Random(1).shuffle(images)
    bad = [p for p in images if read_image(p) is None]
    if bad:
        print("These photos cannot be opened:")
        for p in bad[:20]:
            print("  ", p)
        sys.exit(1)

    classes, src = load_classes()
    per = {}
    for p in images:
        per[p.parent.name] = per.get(p.parent.name, 0) + 1
    print("Found %d photos: %s" % (len(images), ", ".join("%s %d" % (k, v) for k, v in sorted(per.items()))))
    if src:
        print("Classes read from %s:" % src)
    else:
        print("WARNING: yolo_dataset\\dataset.yaml not found. Using the default class order. Check it matches your training yaml.")
    print("  " + "   ".join("%d=%s" % (i + 1, n) for i, n in enumerate(classes)))

    lab = Labeler()
    lab.start(images, classes, scale)
    if len(lab.done) == len(images):
        print("All photos already have label files. Opening at photo 1 for review.")
    elif lab.done:
        print("Resuming at photo %d (%d already done)." % (lab.idx + 1, len(lab.done)))
    if lab.skipped:
        print("Note: %d line(s) in existing label files were not readable and will be dropped if you save that photo." % lab.skipped)

    cv2.namedWindow(WIN, cv2.WINDOW_AUTOSIZE)
    cv2.setMouseCallback(WIN, lab.mouse)
    frames = 0
    while True:
        cv2.imshow(WIN, lab.render())
        k = cv2.waitKey(30) & 0xFF
        frames += 1
        if k != 255 and lab.key(k):
            break
        if frames > 5 and cv2.getWindowProperty(WIN, cv2.WND_PROP_VISIBLE) < 1:
            if lab.dirty:
                lab.save()
            break
    cv2.destroyAllWindows()
    summary(images, classes)


main()
