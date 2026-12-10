"""Run from the project folder, with the app closed.
  diag  : why a defect is not boxed (SPACE = analyse, Esc = quit)
  shoot : add photos of a new plate to the gate data (SPACE = save, Esc = quit)
  train : train a new gate and test it (the app's gate is not touched)
  use   : put the new gate into the app (old one is backed up)
"""
import hashlib
import os
import shutil
import sys
import time
from pathlib import Path

import cv2

CAM = 1
GATE = Path("runs/classify/gate/weights/best.pt")
NEW = Path("runs/classify/gate_new/weights/best.pt")


def frames(title):
    """Live view. Yields a clean frame each time SPACE is pressed."""
    cap = cv2.VideoCapture(CAM, cv2.CAP_DSHOW)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                sys.exit("Camera did not give a frame. Close the app and try again.")
            cv2.imshow(title, frame)
            key = cv2.waitKey(1)
            if key == 27:
                return
            if key == 32:
                yield frame.copy()
    finally:
        cap.release()
        cv2.destroyAllWindows()


def label_check(names):
    patch = [k for k, v in names.items() if v == "patches"][0]
    total, big, photos, big_photos = 0, 0, set(), set()
    for txt in Path("det_dataset").rglob("*.txt"):
        if "train" not in txt.parts:
            continue
        for line in txt.read_text().split("\n"):
            v = line.split()
            if len(v) != 5 or int(v[0]) != patch:
                continue
            digest = hashlib.md5(txt.read_bytes()).hexdigest()   # copies of one photo share the label text
            total += 1
            photos.add(digest)
            if float(v[3]) * float(v[4]) > 0.10:
                big += 1
                big_photos.add(digest)
    print("TRAINING patches boxes: %d in %d different photos" % (total, len(photos)))
    print("TRAINING large patches boxes (over 10%% of image): %d in %d different photos" % (big, len(big_photos)))


def diag():
    import forgeinspect_app as app
    from ultralytics import YOLO
    model = YOLO("runs/detect/train-real2/weights/best.pt")
    label_check(model.names)
    print("App: conf %.2f, largest box allowed %.0f%% of zone" % (app.CONF, app.MAX_BOX_FRAC * 100))
    for frame in frames("diag - SPACE to analyse"):
        zone = app.load_zone(frame.shape[1], frame.shape[0], CAM)
        x1, y1, x2, y2 = zone
        zone_area = (x2 - x1) * (y2 - y1)
        cv2.imwrite("diag_frame.jpg", frame)
        for title, region in (("ZONE (as app)", frame[y1:y2, x1:x2]), ("FULL FRAME", frame)):
            res = model.predict(region.copy(), imgsz=app.IMGSZ, conf=0.01, verbose=False)[0]
            rows = sorted(res.boxes, key=lambda b: -float(b.conf[0]))
            patches = [b for b in rows if model.names[int(b.cls[0])] == "patches"]
            print("\n" + title)
            for label, group in (("top 3 any class", rows[:3]), ("top 3 patches", patches[:3])):
                print(" " + label + (": none" if not group else ""))
                for b in group:
                    a, c, d, e = [float(v) for v in b.xyxy[0]]
                    share = (d - a) * (e - c) / zone_area
                    print("   %-15s conf %.2f  %dx%d px  %.0f%% of zone area"
                          % (model.names[int(b.cls[0])], float(b.conf[0]), d - a, e - c, share * 100))


def shoot():
    n = 0
    for frame in frames("shoot - SPACE to save"):
        n += 1
        split = "val" if n % 5 == 0 else "train"
        path = os.path.join("gate_dataset", split, "steel", "new_%d_%d.jpg" % (int(time.time()), n))
        if not cv2.imwrite(path, frame):
            sys.exit("Could not save " + path)
        print("saved", n, path)
    print("Total saved:", n)


def train():
    from ultralytics import YOLO
    YOLO("yolov8n-cls.pt").train(data="gate_dataset", epochs=30, imgsz=224, batch=16, workers=0,
                                 name="gate_new", exist_ok=True)
    model = YOLO(str(NEW))
    print()
    for folder in ("real_data_test/not_steel/normal", "real_data_test/not_steel/led", "gate_dataset/val/steel"):
        res = model(folder, imgsz=224, verbose=False)
        steel = sum(r.names[r.probs.top1] == "steel" for r in res)
        print(folder, ":", steel, "called steel of", len(res))


def use():
    if not NEW.exists():
        sys.exit("No new gate found. Run train first.")
    backup = GATE.with_name("best_old.pt")
    if not backup.exists():
        shutil.copyfile(GATE, backup)
    shutil.copyfile(NEW, GATE)
    print("New gate installed. Old gate saved as", backup)


if __name__ == "__main__":
    jobs = {"diag": diag, "shoot": shoot, "train": train, "use": use}
    if len(sys.argv) != 2 or sys.argv[1] not in jobs:
        sys.exit(__doc__)
    jobs[sys.argv[1]]()
