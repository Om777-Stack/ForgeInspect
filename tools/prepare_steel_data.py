r"""
prepare_steel_data.py

Run from the project folder (D:\project\Model-train-Steel-defects).

You create these folders:
  real_data\steel\normal\     steel photos in normal light + one YOLO .txt label next to each photo
  real_data\steel\led\        steel photos with the LED ring (an empty .txt means "steel, no defects")
  real_data\not_steel\normal\ and real_data\not_steel\led\   non-steel photos, no labels needed
  real_data_test\steel\       test session, same rules as steel (labels needed)
  real_data_test\not_steel\   test session non-steel photos

It builds:
  det_dataset\   detector retraining set: old NEU-DET + your steel photos + non-steel as background
  gate_dataset\  steel / not_steel classifier set (your own photos only)

Steel photos without a .txt label file are left out of detector training (they still go to the
steel / not_steel gate). So you can label only some of your steel photos and still run this.
It stops with a clear message if anything is wrong. It never touches your original photos.
"""
import sys
import shutil
from pathlib import Path

from PIL import Image
import yaml

ROOT = Path.cwd()
REAL = ROOT / "real_data"
TEST = ROOT / "real_data_test"
NEU = ROOT / "yolo_dataset"
DET = ROOT / "det_dataset"
GATE = ROOT / "gate_dataset"
MARKER = ".made_by_prepare_steel_data"

VAL_FRACTION = 0.2        # last 20% of each folder (by file name) goes to validation
REAL_STEEL_REPEAT = 3     # your steel photos are few next to 1370 NEU photos, so they are copied 3x in training
IMG_EXT = {".jpg", ".jpeg", ".png", ".bmp"}
NEAR_DUP_BITS = 3         # photos closer than this (out of 64 bits) are flagged as near-identical

errors = []
warnings = []


def list_images(folder):
    """Images directly in the folder plus images in its direct subfolders (e.g. normal, led)."""
    if not folder.is_dir():
        return []
    found = [p for p in folder.iterdir() if p.is_file() and p.suffix.lower() in IMG_EXT]
    for sub in folder.iterdir():
        if sub.is_dir() and not sub.name.startswith("."):
            found.extend(p for p in sub.iterdir() if p.is_file() and p.suffix.lower() in IMG_EXT)
    return sorted(found, key=lambda p: (str(p.parent), p.name))


def uname(p):
    """Unique file name that includes the subfolder, so normal/photo1 and led/photo1 do not clash."""
    return "%s_%s" % (p.parent.name, p.stem)


def ahash(path):
    img = Image.open(path).convert("L").resize((8, 8))
    px = list(img.tobytes())
    mean = sum(px) / 64.0
    bits = 0
    for v in px:
        bits = (bits << 1) | (1 if v > mean else 0)
    return bits


def check_images(paths, label):
    sizes = {}
    good = []
    for p in paths:
        try:
            with Image.open(p) as im:
                im.verify()
            with Image.open(p) as im:
                sizes[im.size] = sizes.get(im.size, 0) + 1
            good.append(p)
        except Exception:
            errors.append("Cannot open image: %s" % p)
    if len(sizes) > 1:
        desc = ", ".join("%dx%d: %d" % (w, h, n) for (w, h), n in sizes.items())
        warnings.append("%s has mixed image sizes (%s). Use the same camera settings for all photos." % (label, desc))
    return good


def count_near_dups(paths):
    hashes = []
    dups = 0
    for p in paths:
        try:
            h = ahash(p)
        except Exception:
            continue
        if any(bin(h ^ o).count("1") < NEAR_DUP_BITS for o in hashes):
            dups += 1
        hashes.append(h)
    return dups


def check_label(txt, num_classes):
    problems = []
    text = txt.read_text().strip()
    if not text:
        return problems
    for i, line in enumerate(text.splitlines(), 1):
        parts = line.split()
        if len(parts) != 5:
            problems.append("%s line %d: expected 5 numbers, got %d" % (txt.name, i, len(parts)))
            continue
        try:
            cls = int(parts[0])
            vals = [float(x) for x in parts[1:]]
        except ValueError:
            problems.append("%s line %d: not numbers" % (txt.name, i))
            continue
        if cls < 0 or cls >= num_classes:
            problems.append("%s line %d: class id %d is outside 0-%d" % (txt.name, i, cls, num_classes - 1))
        if any(v < 0 or v > 1 for v in vals):
            problems.append("%s line %d: box values must be between 0 and 1" % (txt.name, i))
    return problems


def split_last(paths, fraction):
    """Split each subfolder on its own: the last 20% (by file name) of every subfolder goes to validation."""
    groups = {}
    for p in paths:
        groups.setdefault(str(p.parent), []).append(p)
    train, val = [], []
    for key in sorted(groups):
        g = sorted(groups[key], key=lambda p: p.name)
        n_val = max(1, int(round(len(g) * fraction))) if len(g) > 1 else 0
        if n_val == 0:
            train.extend(g)
        else:
            train.extend(g[:-n_val])
            val.extend(g[-n_val:])
    return train, val


def prepare_out(folder):
    if folder.exists():
        if not (folder / MARKER).exists():
            print("STOP: %s already exists and was not made by this script. Rename or delete it, then run again." % folder)
            sys.exit(1)
        shutil.rmtree(folder)
    folder.mkdir(parents=True)
    (folder / MARKER).write_text("generated")


def copy_steel(paths, img_dir, lbl_dir, prefix, repeat=1):
    for p in paths:
        lbl = p.with_suffix(".txt")
        for r in range(repeat):
            tag = "" if repeat == 1 else "_r%d" % (r + 1)
            name = "%s%s%s" % (prefix, uname(p), tag)
            shutil.copy2(p, img_dir / (name + p.suffix.lower()))
            shutil.copy2(lbl, lbl_dir / (name + ".txt"))


def copy_background(paths, img_dir, lbl_dir, prefix):
    for p in paths:
        name = prefix + uname(p)
        shutil.copy2(p, img_dir / (name + p.suffix.lower()))
        (lbl_dir / (name + ".txt")).write_text("")


def copy_gate(paths, folder, prefix):
    folder.mkdir(parents=True, exist_ok=True)
    for p in paths:
        shutil.copy2(p, folder / (prefix + uname(p) + p.suffix.lower()))


def main():
    # ---- NEU-DET base dataset and class names ----
    neu_yaml = NEU / "dataset.yaml"
    names = None
    if not neu_yaml.is_file():
        errors.append("Missing %s" % neu_yaml)
    else:
        cfg = yaml.safe_load(neu_yaml.read_text())
        names = cfg.get("names")
        if isinstance(names, dict):
            names = [names[k] for k in sorted(names)]
    for sub in ["images/train", "images/val", "labels/train", "labels/val"]:
        if not (NEU / sub).is_dir():
            errors.append("Missing folder %s" % (NEU / sub))
    num_classes = len(names) if names else 6

    # ---- your photos ----
    steel = list_images(REAL / "steel")
    bg = list_images(REAL / "not_steel")
    t_steel = list_images(TEST / "steel")
    t_bg = list_images(TEST / "not_steel")

    if not steel:
        errors.append("No images in %s" % (REAL / "steel"))
    if not bg:
        errors.append("No images in %s" % (REAL / "not_steel"))
    if not t_steel and not t_bg:
        warnings.append("No test session found in real_data_test. You will have no honest way to measure results.")

    steel = check_images(steel, "real_data\\steel")
    bg = check_images(bg, "real_data\\not_steel")
    t_steel = check_images(t_steel, "real_data_test\\steel")
    t_bg = check_images(t_bg, "real_data_test\\not_steel")

    # steel photos without a label file are left out of detector training; they still feed the gate
    steel_all, t_steel_all = steel, t_steel
    steel = [p for p in steel_all if p.with_suffix(".txt").is_file()]
    t_steel = [p for p in t_steel_all if p.with_suffix(".txt").is_file()]
    for everything, kept, tag in [(steel_all, steel, "real_data\\steel"), (t_steel_all, t_steel, "real_data_test\\steel")]:
        if everything and len(kept) < len(everything):
            warnings.append("%d of %d photos in %s have no label file. They are left out of detector training and testing, but the steel/not_steel gate still uses them. Label more with label_steel.py to use them." % (len(everything) - len(kept), len(everything), tag))
    if steel_all and not steel:
        errors.append("No steel photo has a label file yet. Run label_steel.py first.")
    for group in (steel, t_steel):
        for p in group:
            errors.extend(check_label(p.with_suffix(".txt"), num_classes))

    # non-steel photos must not carry boxes
    for group in (bg, t_bg):
        for p in group:
            lbl = p.with_suffix(".txt")
            if lbl.is_file() and lbl.read_text().strip():
                errors.append("%s is in a not_steel folder but has boxes in its label file" % p.name)

    # near-duplicates (warning only)
    for group, tag in [(steel, "steel"), (bg, "not_steel")]:
        d = count_near_dups(group)
        if d:
            warnings.append("%d of %d photos in %s look almost identical to an earlier one. More variety helps more than more copies." % (d, len(group), tag))

    # test session must not contain photos that look the same as training photos
    try:
        train_hashes = [ahash(p) for p in steel_all + bg]
        leaked = 0
        for p in t_steel_all + t_bg:
            h = ahash(p)
            if any(bin(h ^ o).count("1") < NEAR_DUP_BITS for o in train_hashes):
                leaked += 1
        if leaked:
            warnings.append("%d test photo(s) look almost identical to a training photo. Shoot the test session on a different day or with different lighting so the test is honest." % leaked)
    except Exception as ex:
        warnings.append("The test-leak check could not run (%s). Everything else is fine." % ex)

    if errors:
        print("\nPROBLEMS (fix these, then run again):")
        for e in errors[:40]:
            print("  -", e)
        if len(errors) > 40:
            print("  ... and %d more" % (len(errors) - 40))
        if warnings:
            print("\nWarnings:")
            for w in warnings:
                print("  -", w)
        sys.exit(1)

    # ---- split ----
    s_train, s_val = split_last(steel, VAL_FRACTION)          # labelled steel only (detector)
    g_train, g_val = split_last(steel_all, VAL_FRACTION)      # all steel (gate needs no boxes)
    b_train, b_val = split_last(bg, VAL_FRACTION)

    # ---- detector dataset ----
    prepare_out(DET)
    for kind in ("train", "val", "test"):
        (DET / "images" / kind).mkdir(parents=True)
        (DET / "labels" / kind).mkdir(parents=True)
    copy_steel(s_train, DET / "images/train", DET / "labels/train", "steel_", REAL_STEEL_REPEAT)
    copy_steel(s_val, DET / "images/val", DET / "labels/val", "steel_")
    copy_background(b_train, DET / "images/train", DET / "labels/train", "bg_")
    copy_background(b_val, DET / "images/val", DET / "labels/val", "bg_")
    copy_steel(t_steel, DET / "images/test", DET / "labels/test", "tsteel_")
    copy_background(t_bg, DET / "images/test", DET / "labels/test", "tbg_")

    det_cfg = {
        "path": ROOT.as_posix(),
        "train": ["yolo_dataset/images/train", "det_dataset/images/train"],
        "val": ["yolo_dataset/images/val", "det_dataset/images/val"],
        "test": "det_dataset/images/test",
        "nc": num_classes,
        "names": names if names else ["crazing", "inclusion", "patches", "pitted_surface", "rolled-in_scale", "scratches"],
    }
    (DET / "dataset_real.yaml").write_text(yaml.safe_dump(det_cfg, sort_keys=False))

    # ---- gate dataset (your own photos only) ----
    prepare_out(GATE)
    copy_gate(g_train, GATE / "train/steel", "")
    copy_gate(g_val, GATE / "val/steel", "")
    copy_gate(b_train, GATE / "train/not_steel", "")
    copy_gate(b_val, GATE / "val/not_steel", "")
    if t_steel_all:
        copy_gate(t_steel_all, GATE / "test/steel", "")
    if t_bg:
        copy_gate(t_bg, GATE / "test/not_steel", "")

    # ---- report ----
    neu_train = len(list_images(NEU / "images/train"))
    det_train = neu_train + len(s_train) * REAL_STEEL_REPEAT + len(b_train)
    ratio = 100.0 * len(b_train) / det_train
    n_boxes = sum(len([l for l in p.with_suffix(".txt").read_text().splitlines() if l.strip()]) for p in steel)

    print("\nDONE. Nothing in your original folders was changed.\n")
    print("Your photos:  steel %d (%d labelled, %d boxes) | not_steel %d" % (len(steel_all), len(steel), n_boxes, len(bg)))
    print("Test session: steel %d (%d labelled) | not_steel %d" % (len(t_steel_all), len(t_steel), len(t_bg)))
    labelled = set(steel)
    for tag, group in [("steel", steel_all), ("not_steel", bg)]:
        per = {}
        lab = {}
        for p in group:
            per[p.parent.name] = per.get(p.parent.name, 0) + 1
            if p in labelled:
                lab[p.parent.name] = lab.get(p.parent.name, 0) + 1
        if len(per) > 1 or tag == "steel":
            if tag == "steel":
                text = ", ".join("%s %d (labelled %d)" % (k, v, lab.get(k, 0)) for k, v in sorted(per.items()))
            else:
                text = ", ".join("%s %d" % (k, v) for k, v in sorted(per.items()))
            print("By folder:    %s -> %s" % (tag, text))
    print("Detector split: labelled steel train %d / val %d | not_steel train %d / val %d" % (len(s_train), len(s_val), len(b_train), len(b_val)))
    print("Gate split:     steel train %d / val %d" % (len(g_train), len(g_val)))
    print("Detector training set: %d NEU + %d real steel (x%d) + %d background = %d images" % (neu_train, len(s_train) * REAL_STEEL_REPEAT, REAL_STEEL_REPEAT, len(b_train), det_train))
    print("Background share of detector training set: %.1f%%" % ratio)
    if ratio > 15:
        print("  (Ultralytics guidance is about 0-10%; this is higher. Fine to try, watch for missed scratches.)")
    if warnings:
        print("\nWarnings:")
        for w in warnings:
            print("  -", w)
    print("\nCreated: det_dataset\\dataset_real.yaml and gate_dataset\\")


main()
