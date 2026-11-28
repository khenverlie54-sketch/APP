#!/usr/bin/env python3
"""Total-amount accuracy for the PesoCount thesis.

Mirrors the app's rules: detections >= --conf count toward the total; if any detection sits between
--min-conf and --conf the app would say "not sure, rescan" and announce nothing; class-agnostic NMS
removes duplicate boxes on the same bill.

Example:
  python eval_totals.py --weights best.pt --images dataset/test/images --labels dataset/test/labels
"""
import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

from ultralytics import YOLO

IMG_EXT = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", required=True)
    ap.add_argument("--images", required=True, help="folder of test images")
    ap.add_argument("--labels", required=True, help="folder of YOLO .txt label files for those images")
    ap.add_argument("--classes", default=str(Path(__file__).resolve().parent.parent / "model" / "labels.json"))
    ap.add_argument("--conf", type=float, default=0.6, help="same as confThreshold in config.js")
    ap.add_argument("--min-conf", type=float, default=0.3, help="same as uncertainThreshold in config.js")
    ap.add_argument("--iou", type=float, default=0.45, help="same as nmsIou in config.js")
    ap.add_argument("--imgsz", type=int, default=640, help="same as inputSize in config.js")
    ap.add_argument("--csv", default="eval_totals_per_image.csv")
    args = ap.parse_args()

    values = [c["value"] for c in json.load(open(args.classes, encoding="utf8"))["classes"]]
    model = YOLO(args.weights)

    images = sorted(p for p in Path(args.images).iterdir() if p.suffix.lower() in IMG_EXT)
    if not images:
        sys.exit("No images found in " + args.images)

    rows = []
    by_n = defaultdict(lambda: {"n": 0, "announced": 0, "exact": 0, "count_ok": 0})
    for img in images:
        lab = Path(args.labels) / (img.stem + ".txt")
        gt = []
        if lab.exists():
            for line in lab.read_text().splitlines():
                if line.strip():
                    gt.append(values[int(line.split()[0])])
        gt_total, gt_n = sum(gt), len(gt)

        r = model.predict(str(img), conf=args.min_conf, iou=args.iou, agnostic_nms=True,
                          imgsz=args.imgsz, verbose=False)[0]
        confs = r.boxes.conf.tolist()
        classes = [int(c) for c in r.boxes.cls.tolist()]
        accepted = [values[c] for c, s in zip(classes, confs) if s >= args.conf]
        uncertain = [s for s in confs if s < args.conf]

        rescan = len(uncertain) > 0
        pred_total, pred_n = sum(accepted), len(accepted)
        exact = (not rescan) and pred_total == gt_total
        count_ok = (not rescan) and pred_n == gt_n

        b = by_n[gt_n]
        b["n"] += 1
        b["announced"] += 0 if rescan else 1
        b["exact"] += 1 if exact else 0
        b["count_ok"] += 1 if count_ok else 0
        rows.append((img.name, gt_n, gt_total, pred_n, pred_total, "rescan" if rescan else "announce", int(exact)))

    n = len(rows)
    announced = [r for r in rows if r[5] == "announce"]
    exact_all = sum(r[6] for r in rows)
    exact_ann = sum(r[6] for r in announced)
    mae = (sum(abs(r[4] - r[2]) for r in announced) / len(announced)) if announced else float("nan")
    wrong_announced = len(announced) - exact_ann

    print(f"\nImages evaluated: {n}")
    print(f"Total-amount accuracy (all images, rescan counts as a miss): {exact_all / n:.1%}")
    print(f"Rescan rate (app asks user to try again):                    {(n - len(announced)) / n:.1%}")
    if announced:
        print(f"Accuracy when the app announces a total:                      {exact_ann / len(announced):.1%}")
        print(f"Wrong totals announced:                                       {wrong_announced} of {len(announced)}")
        print(f"Mean absolute error of announced totals:                      {mae:.1f} pesos")
    print("\nBy number of bills in the photo:")
    print(f"{'bills':>5} {'photos':>7} {'announced':>10} {'total exact':>12} {'count ok':>9}")
    for k in sorted(by_n):
        b = by_n[k]
        print(f"{k:>5} {b['n']:>7} {b['announced']:>10} {b['exact'] / b['n']:>12.1%} {b['count_ok'] / b['n']:>9.1%}")

    with open(args.csv, "w", encoding="utf8") as f:
        f.write("image,true_bills,true_total,pred_bills,pred_total,app_action,total_exact\n")
        for r in rows:
            f.write(",".join(map(str, r)) + "\n")
    print(f"\nPer-image results saved to {args.csv}")


if __name__ == "__main__":
    main()
