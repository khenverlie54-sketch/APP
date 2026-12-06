// Peso Visual settings. Edit these to tune the app without touching the logic.
export const CONFIG = {
  // Model file exported from YOLOv8/YOLO11 (see training/README.md).
  modelPath: "model/banknotes.onnx",
  labelsPath: "model/labels.json",

  // Must match the imgsz you used when exporting the model (640 default, 416 is faster on phones).
  inputSize: 416,

  // Detection thresholds
  confThreshold: 0.8,     // detections at or above this count toward the total
  uncertainThreshold: 0.5, // between this and confThreshold, and bill-sized = "not sure about one bill". Below this: ignored as noise
  nmsIou: 0.45,           // class-agnostic NMS: removes duplicate boxes on the same bill

  // Framing guidance
  edgeMargin: 0.02,       // box within 2% of the frame edge = bill is cut off
  overlapRatio: 0.12,     // overlap area / smaller box area above this = bills overlapping
  minAreaRatio: 0.02,     // smallest bill under 2% of the frame = too far away

  // Stability: a result must repeat this many frames in a row before it is announced
  stableFrames: 3,
  edgeConfidence: 0.9,      // a bill touching the picture edge still counts when the model is at least this sure of it
  graceFrames: 2,           // a shaky or blurred frame in between does not restart the hold
  fastScore: 0.92,          // when every bill scores at least this...
  fastFrames: 2,            // ...announce after this many frames
  fastMs: 700,              // ...and this long (about 0.7 seconds)
  stableMs: 1500,           // ...and it must also stay the same for this long (about 1.5 seconds)
  unlockMs: 2500,           // a bill that stays unclear this long counts as "gone", so the next one is announced
  emptyFramesToReset: 2,
  autoStartSeconds: 3,        // the start screen counts down and starts by itself (if the phone allows sound without a tap)
  tallyGapMs: 1000,           // one-at-a-time mode: the scene must be empty this long before the next bill counts
  dirCooldownMs: 2500,      // "move the bill left" can repeat this often while the user is adjusting
  guidanceCooldownMs: 3500, // minimum gap between spoken guidance messages

  // Lighting check (average brightness 0-255 of the camera picture). UNTUNED: adjust after testing on real phones.
  // Use ?debug=1 to see the live brightness number next to the bill count.
  darkMean: 40,            // average brightness below this = too dark
  brightMean: 215,         // above this = too bright
  blownFraction: 0.35,     // share of nearly-white pixels above this = glare / washed out
  lightFrames: 4,          // lighting must be bad this many frames in a row before speaking
  lightCooldownMs: 8000,   // minimum gap between spoken lighting messages

  // Languages that have recorded clips in audio/<lang>/ (see audio.js). Others use the phone's voice.
  audioLangs: ["fil", "en"],

  // Loop speed (ms between detections). Phones are slow on wasm, so don't go too low.
  loopDelayMs: 150,

  appVersion: "1.0.0",
};
