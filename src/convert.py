"""
Convert NEU-DET (Pascal VOC XML) to YOLO format and build the train / val /
held-out split.

Run from the folder that contains IMAGES/ and ANNOTATIONS/:
    python src/convert.py

If splits/train.txt, splits/val.txt and splits/test.txt exist, they are used
as they are. That reproduces the exact split the released weights were
trained on. If they do not exist, a new random split (seed 42) is made and
saved to splits/.

Output:
    yolo_dataset/images|labels/train, val    training and validation data
    yolo_dataset/dataset.yaml                data file for `yolo detect train`
    held_out_test/images|labels              30 images never used in training
                                             or model selection
"""
import os
import random
import shutil
import sys
import xml.etree.ElementTree as ET

CLASSES = ["crazing", "inclusion", "patches", "pitted_surface",
           "rolled-in_scale", "scratches"]
IMG_DIR = "IMAGES"
ANN_DIR = "ANNOTATIONS"
OUT_DIR = "yolo_dataset"
TEST_DIR = "held_out_test"
SPLIT_DIR = "splits"
N_VAL, N_TEST = 370, 30
SEED = 42
IMG_EXT = (".jpg", ".jpeg", ".png", ".bmp")


def xml_to_yolo(xml_path):
    """Return YOLO label lines for one Pascal VOC XML file."""
    root = ET.parse(xml_path).getroot()
    size = root.find("size")
    w = int(size.find("width").text)
    h = int(size.find("height").text)
    lines = []
    for obj in root.findall("object"):
        name = obj.find("name").text.strip()
        if name not in CLASSES:
            print(f"WARNING: unknown class '{name}' in {xml_path}, skipped")
            continue
        bb = obj.find("bndbox")
        xmin = float(bb.find("xmin").text)
        ymin = float(bb.find("ymin").text)
        xmax = float(bb.find("xmax").text)
        ymax = float(bb.find("ymax").text)
        cx = (xmin + xmax) / (2 * w)
        cy = (ymin + ymax) / (2 * h)
        bw = (xmax - xmin) / w
        bh = (ymax - ymin) / h
        lines.append(f"{CLASSES.index(name)} {cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f}")
    return lines


def read_list(path):
    with open(path) as f:
        return [line.strip() for line in f if line.strip()]


def get_splits():
    files = {s: os.path.join(SPLIT_DIR, f"{s}.txt")
             for s in ("train", "val", "test")}
    if all(os.path.exists(p) for p in files.values()):
        print("Using existing splits/ (reproduces the released split)")
        return {s: read_list(p) for s, p in files.items()}

    images = sorted(f for f in os.listdir(IMG_DIR)
                    if f.lower().endswith(IMG_EXT))
    random.Random(SEED).shuffle(images)
    splits = {
        "train": images[:-(N_VAL + N_TEST)],
        "val": images[-(N_VAL + N_TEST):-N_TEST],
        "test": images[-N_TEST:],
    }
    os.makedirs(SPLIT_DIR, exist_ok=True)
    for s, names in splits.items():
        with open(files[s], "w") as f:
            f.write("\n".join(names) + "\n")
    print(f"New random split (seed {SEED}) saved to {SPLIT_DIR}/")
    return splits


def build(split, names, img_root, lab_root):
    os.makedirs(img_root, exist_ok=True)
    os.makedirs(lab_root, exist_ok=True)
    skipped = 0
    for img in names:
        stem = os.path.splitext(img)[0]
        xml_path = os.path.join(ANN_DIR, stem + ".xml")
        if not os.path.exists(xml_path):
            skipped += 1
            continue
        lines = xml_to_yolo(xml_path)
        if not lines:
            skipped += 1
            continue
        shutil.copy(os.path.join(IMG_DIR, img), os.path.join(img_root, img))
        with open(os.path.join(lab_root, stem + ".txt"), "w") as f:
            f.write("\n".join(lines))
    print(f"{split}: {len(names) - skipped} images written, {skipped} skipped")


def main():
    for d in (OUT_DIR, TEST_DIR):
        if os.path.exists(d):
            sys.exit(f"'{d}' already exists. Move or delete it first so "
                     "nothing is overwritten.")

    splits = get_splits()
    build("train", splits["train"],
          f"{OUT_DIR}/images/train", f"{OUT_DIR}/labels/train")
    build("val", splits["val"],
          f"{OUT_DIR}/images/val", f"{OUT_DIR}/labels/val")
    build("test", splits["test"],
          f"{TEST_DIR}/images", f"{TEST_DIR}/labels")

    with open(f"{OUT_DIR}/dataset.yaml", "w") as f:
        f.write(f"path: {os.path.abspath(OUT_DIR)}\n")
        f.write("train: images/train\n")
        f.write("val: images/val\n")
        f.write(f"test: {os.path.abspath(TEST_DIR)}/images\n")
        f.write(f"nc: {len(CLASSES)}\n")
        f.write(f"names: {CLASSES}\n")
    print(f"Done. Data file: {OUT_DIR}/dataset.yaml")


if __name__ == "__main__":
    main()
