"""
Train the PesoCount banknote detector on your own computer (CPU or NVIDIA GPU).

One command does everything:
  1. unzips your Roboflow YOLOv8 export (or reads the unzipped folder)
  2. keeps banknotes only (P20, 50, 100, 200, 500, 1000 and polymer 1000)
  3. trains YOLOv8n
  4. exports banknotes.onnx and writes labels.json

Example (Windows PowerShell, from the training folder):
  python train_local.py --data "C:\\Users\\you\\Downloads\\Philippine Banknotes.v1-visual-image.yolov8.zip"

Stopped or the laptop restarted? Run the SAME command again with --resume.
Everything is kept in the work folder (default: ./work).
"""
import argparse
import json
import os
import re
import shutil
import sys
import zipfile
from pathlib import Path

import yaml

# Banknotes only. A class name must match this whole pattern to be kept.
KEEP = r"(20|50|100|200|500|1000)_Pesos|Polymer_1000_Pesos"
IMG_EXT = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def to_box(p):
    """A label row is either a box (5 values) or a polygon (class + x,y pairs).
    This dataset mixes both, which makes Ultralytics throw away photos. Turn polygons into boxes."""
    if len(p) == 5:
        return p
    if len(p) >= 7 and len(p) % 2 == 1:
        xs = [float(v) for v in p[1::2]]
        ys = [float(v) for v in p[2::2]]
        x0, x1, y0, y1 = min(xs), max(xs), min(ys), max(ys)
        return [p[0], f"{(x0 + x1) / 2:.6f}", f"{(y0 + y1) / 2:.6f}", f"{x1 - x0:.6f}", f"{y1 - y0:.6f}"]
    return None


def log(*a):
    print(*a, flush=True)


def prepare_raw(data: Path, work: Path) -> Path:
    """Return the folder that holds data.yaml (unzipping if needed)."""
    if data.is_dir() and not any(data.rglob("data.yaml")):
        zips = sorted(data.glob("*.zip"))      # a folder that contains the zip: use the zip
        if zips:
            log("Found zip in folder:", zips[0].name)
            data = zips[0]
    if not data.exists():
        sys.exit(f"Cannot find {data}. Put the path in quotes, e.g. --data \"C:\\Users\\you\\Downloads\\AI training\\file.zip\"")
    if data.is_file() and data.suffix.lower() == ".zip":
        raw = work / "raw"
        if not any(raw.rglob("data.yaml")) if raw.exists() else True:
            log(f"Unzipping {data.name} (a few minutes for a big file)...")
            shutil.rmtree(raw, ignore_errors=True)
            raw.mkdir(parents=True)
            with zipfile.ZipFile(data) as z:
                z.extractall(raw)
        else:
            log("Already unzipped, reusing", raw)
        data = raw
    yamls = list(data.rglob("data.yaml"))
    if not yamls:
        sys.exit(f"No data.yaml found under {data}. Use the Roboflow export in YOLOv8 format.")
    return yamls[0].parent


def build_bills_dataset(src: Path, out: Path):
    """Copy only banknote photos/boxes into `out`, renumbering classes. Returns class names."""
    cfg = yaml.safe_load(open(src / "data.yaml"))
    nm = cfg["names"]
    nm = [nm[i] for i in sorted(nm)] if isinstance(nm, dict) else list(nm)
    keep_old = [i for i, n in enumerate(nm) if re.fullmatch(KEEP, n)]
    if not keep_old:
        sys.exit(f"No banknote class matched. Classes in the dataset: {nm}")
    remap = {o: n for n, o in enumerate(keep_old)}
    names = [nm[i] for i in keep_old]
    log("Keeping:", names)
    log("Dropping:", [n for i, n in enumerate(nm) if i not in remap])

    shutil.rmtree(out, ignore_errors=True)
    present = {}
    for split in ("train", "valid", "val", "test"):
        d = src / split
        if not (d / "images").is_dir():
            continue
        (out / split / "images").mkdir(parents=True)
        (out / split / "labels").mkdir(parents=True)
        kept = dropped = 0
        for img in (d / "images").iterdir():
            if img.suffix.lower() not in IMG_EXT:
                continue
            lab = d / "labels" / (img.stem + ".txt")
            rows = []
            if lab.exists():
                for line in lab.read_text().splitlines():
                    p = line.split()
                    if not p or int(p[0]) not in remap:
                        continue
                    p = to_box(p)
                    if p:
                        rows.append(" ".join([str(remap[int(p[0])])] + p[1:]))
            if not rows:
                dropped += 1
                continue
            dst = out / split / "images" / img.name
            try:
                os.link(img, dst)
            except OSError:
                shutil.copy2(img, dst)
            (out / split / "labels" / (img.stem + ".txt")).write_text("\n".join(rows))
            kept += 1
        present[split] = out / split
        log(f"  {split:5}: {kept} photos kept, {dropped} left out (coins only)")
    if "train" not in present or not ({"valid", "val"} & set(present)):
        sys.exit("Need train and valid folders in the dataset.")
    return names, present


def write_labels(names, path: Path):
    classes = []
    for n in names:
        m = re.search(r"(\d+)", n)
        classes.append({"name": n, "value": int(m.group(1)), "type": "bill"})
    path.write_text(json.dumps({"classes": classes}, indent=2))
    return classes


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", required=True, help="Roboflow YOLOv8 .zip, or the unzipped folder")
    ap.add_argument("--work", default="work", help="folder for everything this script makes")
    ap.add_argument("--epochs", type=int, default=40, help="40 is a fair start on CPU; 100 if you have a GPU")
    ap.add_argument("--imgsz", type=int, default=416, help="416 is much faster than 640. Set inputSize in config.js to match")
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--fraction", type=float, default=1.0, help="use only part of the training photos, e.g. 0.5, to test quickly")
    ap.add_argument("--model", default="yolov8n.pt")
    ap.add_argument("--cache", choices=["ram", "disk", "none"], default="ram", help="keep decoded photos in memory (about 1 GB). Faster on CPU")
    ap.add_argument("--no-val", action="store_true", help="skip the check after every epoch (saves about 2 min per epoch on CPU); best.pt then equals the last epoch")
    ap.add_argument("--resume", action="store_true", help="continue an interrupted training run")
    args = ap.parse_args()

    work = Path(args.work).resolve()
    work.mkdir(parents=True, exist_ok=True)
    runs = work / "runs"
    last = runs / "pesocount" / "weights" / "last.pt"

    from ultralytics import YOLO
    import torch

    device = 0 if torch.cuda.is_available() else "cpu"
    log("Device:", "NVIDIA GPU" if device == 0 else "CPU (slow but fine, expect hours)")

    ds = work / "dataset_bills"
    def resumable(path):
        """True if last.pt is an unfinished run (a finished run has its training state stripped)."""
        try:
            ck = torch.load(str(path), map_location="cpu", weights_only=False)
            return ck.get("optimizer") is not None and ck.get("epoch", -1) >= 0
        except Exception:
            return False

    if args.resume and last.exists() and (ds / "data_fixed.yaml").exists():
        if resumable(last):
            log("Resuming from", last)
            YOLO(str(last)).train(resume=True)
        else:
            log("Training already finished, skipping straight to evaluation and export.")
    else:
        src = prepare_raw(Path(args.data), work)
        names, splits = build_bills_dataset(src, ds)
        write_labels(names, work / "labels.json")
        fixed = {
            "path": str(ds),
            "train": "train/images",
            "val": f"{'valid' if 'valid' in splits else 'val'}/images",
            "names": {i: n for i, n in enumerate(names)},
        }
        if "test" in splits:
            fixed["test"] = "test/images"
        yaml.safe_dump(fixed, open(ds / "data_fixed.yaml", "w"))

        model = YOLO(args.model)
        model.train(
            data=str(ds / "data_fixed.yaml"),
            imgsz=args.imgsz, epochs=args.epochs, batch=args.batch, workers=args.workers,
            patience=15, device=device, fraction=args.fraction,
            cache=(False if args.cache == "none" else args.cache), val=not args.no_val,
            degrees=10, fliplr=0.0, hsv_v=0.4,
            project=str(runs), name="pesocount", exist_ok=True,
        )

    best = runs / "pesocount" / "weights" / "best.pt"
    if not best.exists():
        sys.exit("Training did not produce best.pt. Re-run with --resume.")
    fixed_yaml = ds / "data_fixed.yaml"
    cfg = yaml.safe_load(open(fixed_yaml))
    log("\nChecking accuracy on the test split...")
    m = YOLO(str(best)).val(data=str(fixed_yaml), split="test" if "test" in cfg else "val",
                            imgsz=args.imgsz, device=device, plots=False)
    log(f"mAP50 {m.box.map50:.3f}   precision {m.box.mp:.3f}   recall {m.box.mr:.3f}")

    onnx = YOLO(str(best)).export(format="onnx", imgsz=args.imgsz, opset=12, simplify=True, dynamic=False)
    shutil.copy(onnx, work / "banknotes.onnx")
    log("\nDONE. Copy these two files into pesocount/model/ :")
    log("  ", work / "banknotes.onnx")
    log("  ", work / "labels.json")
    log(f"Then set inputSize to {args.imgsz} in config.js, and bump CACHE_VERSION in sw.js.")


if __name__ == "__main__":   # required on Windows
    main()
