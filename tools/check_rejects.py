r"""
check_rejects.py

Counts how many NON-STEEL photos the detector wrongly puts boxes on.
Photos that get a box are copied to a 'false_alarms' folder so they can be
added to training as hard negatives.

Usage (from the project folder):
  D:\project\conda\envs\steeldefect\python.exe check_rejects.py <weights> <folder> [conf]

Example:
  D:\project\conda\envs\steeldefect\python.exe check_rejects.py runs/detect/train-8/weights/best.pt real_data_test/not_steel 0.25
"""
import sys
import shutil
from pathlib import Path

IMG_EXT = {".jpg", ".jpeg", ".png", ".bmp"}


def main():
    if len(sys.argv) < 3:
        print("Usage: python check_rejects.py <weights> <folder> [conf]")
        print("Example: python check_rejects.py runs/detect/train-8/weights/best.pt real_data_test/not_steel 0.25")
        sys.exit(1)

    weights = sys.argv[1]
    folder = Path(sys.argv[2])
    conf = float(sys.argv[3]) if len(sys.argv) > 3 else 0.25

    if not Path(weights).is_file():
        print("Weights file not found:", weights)
        sys.exit(1)
    images = sorted(p for p in folder.iterdir() if p.is_file() and p.suffix.lower() in IMG_EXT) if folder.is_dir() else []
    if not images:
        print("No images found in", folder)
        sys.exit(1)

    out = Path("false_alarms") / (folder.name + "_" + Path(weights).parent.parent.name)
    if out.exists():
        shutil.rmtree(out)
    out.mkdir(parents=True)

    from ultralytics import YOLO
    model = YOLO(weights)
    flagged = 0
    boxes_total = 0
    for p in images:
        res = model.predict(source=str(p), conf=conf, imgsz=640, verbose=False)[0]
        n = len(res.boxes)
        if n > 0:
            flagged += 1
            boxes_total += n
            labels = sorted({res.names[int(c)] for c in res.boxes.cls})
            print("BOX  %s -> %d box(es): %s" % (p.name, n, ", ".join(labels)))
            shutil.copy2(p, out / p.name)

    total = len(images)
    print("\nModel: %s   conf: %.2f   folder: %s" % (weights, conf, folder))
    print("Photos with no box (correctly ignored): %d of %d" % (total - flagged, total))
    print("Photos with a false box:                %d of %d (%.1f%%), %d boxes in total" % (flagged, total, 100.0 * flagged / total, boxes_total))
    if flagged:
        print("Those photos were copied to: %s" % out)


main()
