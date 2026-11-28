# Training the banknote detector

Goal: a small **object detection** model (YOLOv8n or YOLO11n) that draws a box around every bill and labels its denomination. Free Google Colab (GPU runtime) is enough.

## 1. Collect photos

- Classes: `php20, php50, php100, php200, php500, php1000` (edit `model/labels.json` if your list differs).
- Each photo shows **1 to 6 bills** laid flat, not overlapping, on different surfaces.
- Vary: front and back, old and enhanced series, crisp and worn, folded, bright and dim light, different distances and angles, **at least 2 different phones**.
- Start with about 150 to 300 photos, then add more where the model is weak.
- Keep **photos of the same physical bill in the same split** (train, valid or test). Otherwise test accuracy looks better than it really is.

## 2. Annotate

Use Roboflow (free tier) or Label Studio. Draw a box around **each** bill and pick its denomination. Export in **YOLOv8** format. The folder will have `train/`, `valid/`, `test/` and a `data.yaml`.

Check that `names:` in `data.yaml` is in the **same order** as `classes` in `model/labels.json`. See `data.example.yaml`.

## 3. Train (Colab)

`train.py` in this folder does steps 3 and 4 in one go (`python train.py` from the folder that holds `data.yaml`). The cell below is the same thing, step by step.

```python
!pip install -q ultralytics
from ultralytics import YOLO

model = YOLO("yolov8n.pt")              # or "yolo11n.pt"
model.train(
    data="/content/dataset/data.yaml",
    imgsz=640,          # 416 is faster on low-end phones; must match config.js inputSize
    epochs=100,
    batch=16,
    patience=20,
    degrees=10,         # small rotations
    fliplr=0.0,         # no mirror flips: mirrored bills do not exist
    hsv_v=0.4,          # strong brightness changes for dim/bright rooms
    mosaic=1.0,
)
metrics = model.val(split="test")       # mAP50, precision, recall per class
print(metrics.box.map50, metrics.box.maps)
```

## 4. Export to ONNX for the browser

```python
best = YOLO("runs/detect/train/weights/best.pt")
best.export(format="onnx", imgsz=640, opset=12, simplify=True, dynamic=False)
```

Copy `best.onnx` to `pesocount/model/banknotes.onnx`. Expected size: about 12 MB for the `n` models. Then bump `CACHE_VERSION` in `sw.js`.

## 5. Measure what the thesis needs

`eval_totals.py` runs the model on your **test** photos and applies the same rules as the app (confidence threshold, class-agnostic NMS, rescan when any detection is uncertain):

```bash
pip install ultralytics
python training/eval_totals.py --weights best.pt \
  --images dataset/test/images --labels dataset/test/labels --conf 0.6
```

It reports:

- **Total-amount accuracy**: share of photos where the announced total equals the true total (your headline number).
- Rescan rate: share of photos where the app would ask the user to try again instead of announcing.
- Count accuracy and mean absolute error of the total.
- All of the above **per number of bills**, so you can show where accuracy drops.

Also report, from `model.val()`: mAP@0.5, per-class precision and recall, and the confusion matrix (`runs/detect/val/confusion_matrix.png`).

Note: the script scores the model. The app adds framing checks (edge, overlap, too far) on top, which can only make it more cautious, so real-world announced totals should be at least as accurate as this test.

## 6. Ideas for the comparison chapter

- YOLOv8n vs YOLO11n vs a larger input size, comparing mAP, total-amount accuracy and **inference time on your lowest-end phone** (shown in the app's status line and in the CSV log).
- Accuracy on hard cases: worn, folded, dim light, 5 to 6 bills.
- Old NGC vs enhanced NGC notes.
