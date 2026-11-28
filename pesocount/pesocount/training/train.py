"""Train a YOLO model on the banknote dataset and export it for the PesoCount app.

Run in Google Colab (GPU) with the Roboflow YOLOv8 export in the working folder:
    pip install ultralytics
    python train.py

Change BASE to "yolo11n.pt" to compare another model.
"""
from ultralytics import YOLO

BASE = "yolov8n.pt"
IMGSZ = 640          # must match inputSize in config.js
EPOCHS = 100

model = YOLO(BASE)
model.train(
    data="data.yaml",
    epochs=EPOCHS,
    imgsz=IMGSZ,
    batch=16,
    patience=20,     # stop early if validation stops improving
    degrees=10,      # small rotations; bills are not always straight
    fliplr=0.0,      # do NOT mirror: a flipped bill is not a real bill
    hsv_v=0.4,       # brightness variation for dim and bright rooms
)

best = YOLO(str(model.trainer.best))
metrics = best.val(data="data.yaml", split="test", imgsz=IMGSZ)
print("mAP50:", metrics.box.map50, "mAP50-95:", metrics.box.map)

# Fixed-size ONNX with raw output; the app does its own NMS.
path = best.export(format="onnx", imgsz=IMGSZ, opset=12, simplify=True)
print("Exported:", path)
print("Copy it to pesocount/model/banknotes.onnx and bump CACHE_VERSION in sw.js")
