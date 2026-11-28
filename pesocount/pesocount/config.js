// PesoCount settings. Edit these to tune the app without touching the logic.
export const CONFIG = {
  // Model file exported from YOLOv8/YOLO11 (see training/README.md).
  modelPath: "model/banknotes.onnx",
  labelsPath: "model/labels.json",

  // Must match the imgsz you used when exporting the model (640 default, 416 is faster on phones).
  inputSize: 416,

  // Detection thresholds
  confThreshold: 0.6,     // detections at or above this count toward the total
  uncertainThreshold: 0.3, // between this and confThreshold = "not sure about one bill"
  nmsIou: 0.45,           // class-agnostic NMS: removes duplicate boxes on the same bill

  // Framing guidance
  edgeMargin: 0.02,       // box within 2% of the frame edge = bill is cut off
  overlapRatio: 0.12,     // overlap area / smaller box area above this = bills overlapping
  minAreaRatio: 0.02,     // smallest bill under 2% of the frame = too far away

  // Stability: a result must repeat this many frames in a row before it is announced
  stableFrames: 3,
  emptyFramesToReset: 2,
  guidanceCooldownMs: 3500, // minimum gap between spoken guidance messages

  // Lighting check (average brightness 0-255 of the camera picture). UNTUNED: adjust after testing on real phones.
  // Use ?debug=1 to see the live brightness number next to the bill count.
  darkMean: 40,            // average brightness below this = too dark
  brightMean: 215,         // above this = too bright
  blownFraction: 0.35,     // share of nearly-white pixels above this = glare / washed out
  lightFrames: 4,          // lighting must be bad this many frames in a row before speaking
  lightCooldownMs: 8000,   // minimum gap between spoken lighting messages

  // Loop speed (ms between detections). Phones are slow on wasm, so don't go too low.
  loopDelayMs: 150,

  appVersion: "1.0.0",
};
