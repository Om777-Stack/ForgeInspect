"""Run the ForgeInspect detector on an image or a folder of images.

    python predict.py path/to/image.jpg
    python predict.py path/to/folder --conf 0.4 --out results_out
"""
import argparse
from pathlib import Path

HERE = Path(__file__).resolve().parent
WEIGHTS = HERE / "weights" / "best.pt"
IMAGE_TYPES = {".jpg", ".jpeg", ".png", ".bmp"}


def find_images(source):
    source = Path(source)
    if source.is_dir():
        return sorted(p for p in source.iterdir() if p.suffix.lower() in IMAGE_TYPES)
    if source.is_file() and source.suffix.lower() in IMAGE_TYPES:
        return [source]
    return []


def main(argv=None):
    ap = argparse.ArgumentParser(description="Detect steel surface defects.")
    ap.add_argument("source", help="image file or folder")
    ap.add_argument("--conf", type=float, default=0.25, help="minimum confidence (default 0.25)")
    ap.add_argument("--out", default="predictions", help="output folder (default predictions)")
    ap.add_argument("--weights", default=str(WEIGHTS), help="model file (default weights/best.pt)")
    args = ap.parse_args(argv)

    images = find_images(args.source)
    if not images:
        ap.error("no jpg, png or bmp image found at " + args.source)

    from ultralytics import YOLO
    model = YOLO(args.weights)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    for path in images:
        result = model.predict(str(path), conf=args.conf, imgsz=640, verbose=False)[0]
        target = out / (path.stem + "_" + path.suffix[1:].lower() + "_pred.jpg")
        result.save(filename=str(target))
        print("%s: %d box(es) -> %s" % (path.name, len(result.boxes), target))
        for box in result.boxes:
            print("    %-16s %.2f" % (result.names[int(box.cls[0])], float(box.conf[0])))


if __name__ == "__main__":
    main()
