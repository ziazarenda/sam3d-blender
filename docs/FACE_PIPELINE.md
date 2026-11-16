# Face pipeline contract

This document records the exact preprocessing / postprocessing contract that
`engine/src/face/` implements.  It was derived from the upstream MediaPipe
sources (Apache-2.0) **and** validated numerically against the official
`google-ai-edge/mediapipe` Python runtime.

Reference implementation (upstream, Apache-2.0):

| Piece | Upstream file |
|---|---|
| BlazeFace detection | `mediapipe/tasks/cc/vision/face_detector/face_detector_graph.cc` |
| Box decoding | `mediapipe/calculators/tensor/tensors_to_detections_calculator.cc` |
| Anchors | `mediapipe/calculators/tensor/ssd_anchors_calculator.cc` |
| Letterbox | `mediapipe/calculators/tensor/image_to_tensor_utils.cc` (`PadRoi`) |
| RoI rotation | `mediapipe/calculators/util/detections_to_rects_calculator.cc` |
| Landmarks | `mediapipe/tasks/cc/vision/face_landmarker/face_landmarks_detector_graph.cc` |
| Blendshapes | `mediapipe/tasks/cc/vision/face_landmarker/face_blendshapes_graph.cc` |

## Models

| File | Shape | Notes |
|---|---|---|
| `face_detector.onnx` | in `[1,128,128,3]` → out `regressors [1,896,16]`, `classificators [1,896,1]` | BlazeFace short range |
| `face_landmarks_detector.onnx` | in `[N,256,256,3]` → out `Identity [N,1,1,1434]`, `Identity_1 [N,1,1,1]` | Face Mesh V2, 478 landmarks |
| `face_blendshapes.onnx` | in `[1,146,2]` → out `[52]` | HUND MLP-Mixer, ARKit coefficients |

The ONNX files are TFLite→ONNX conversions of the models inside Google's
`face_landmarker.task` bundle.  They were verified to be **bit-identical** to
the original TFLite models (`logit` correlation `1.000000`, max difference
`0.0000`), so any behaviour difference is a bug in *our* code, never in the
conversion.

## Stage 1 — face detection

1. **Letterbox** (`PadRoi`): the image keeps its aspect ratio and is centred in
   a `128×128` square; the remaining border is black.
   * `scale = 128 / max(W, H)`
   * `offset_x = (128 - W*scale) / 2`, `offset_y = (128 - H*scale) / 2`
   * source coordinate of destination pixel `(u, v)` is
     `((u - offset_x)/scale, (v - offset_y)/scale)`
2. **Normalize** to `[-1, 1]`: `value / 127.5 - 1.0`.
3. **Anchors** (`SsdAnchorsCalculator`, `fixed_anchor_size`, aspect ratio 1.0):
   * 4 layers with strides `[8, 16, 16, 16]`, `min_scale = 0.1484375`,
     `max_scale = 0.75`, `interpolated_scale_aspect_ratio = 1.0`
   * consecutive layers with the same stride are merged, and each contributes
     its own scale plus the geometric mean with the next scale
   * layer 0 (stride 8): `16×16` cells × 2 scales = 512 anchors
   * layer 1 (stride 16): `8×8` cells × 6 scales = 384 anchors
   * total **896** anchors, anchor centre `((x + 0.5)/fm, (y + 0.5)/fm)`
4. **Decode** (`TensorsToDetectionsCalculator`, XYWH box format because
   `reverse_output_order` is set for the short range model):
   * `cx = raw[0] / 128 + anchor.x`, `cy = raw[1] / 128 + anchor.y`
   * `w = raw[2] / 128`, `h = raw[3] / 128`
   * keypoint *k* is `(raw[4 + 2k] / 128 + anchor.x, raw[5 + 2k] / 128 + anchor.y)`
   * score = `sigmoid(raw_classifier)`, clipped at ±100
5. **Filter** at `min_detection_confidence` (0.5) and run **weighted NMS**
   with an IoU threshold of 0.3.
6. **Unletterbox** the box and the keypoints back onto the source image.

## Stage 2 — landmarks

1. **RoI** (`DetectionsToRects` + `RectTransformation`):
   * centre = detection box centre, in pixels
   * size = detection box size × `1.5`, in pixels
   * rotation aligns the RoI x axis with the eye keypoints:
     `rotation = normalize(target_angle - atan2(-(dy), dx))` with
     `target_angle = 0`, `d = kp1 - kp0` in **pixel** space
2. **Crop**: the rotated rectangle is resampled into a `256×256` buffer with
   bilinear interpolation (black outside the image), then normalized to
   `[0, 1]`.
3. **Decode**: the model emits `478 × 3` values in the 256-pixel crop space;
   dividing by 256 gives crop-normalized coordinates.
4. **Project** back onto the image:
   * `x = cx + (u - 0.5) * a * cos(r) - (v - 0.5) * b * sin(r)`
   * `y = cy + (u - 0.5) * a * sin(r) + (v - 0.5) * b * cos(r)`
   * `z = z_crop * a` (scaled by the RoI width)
   where `a` and `b` are the RoI width and height in pixels.
5. **Presence**: `sigmoid(Identity_1)` is the face-presence probability.

## Stage 3 — blendshapes

* The blendshape model consumes the **x/y pixel coordinates** of a fixed
  146-landmark subset of the 478 landmarks
  (`kBlendshapeLandmarkSubset` in `engine/src/face/face_constants.hpp`).
* The model normalizes its own input (centroid subtraction and a uniform
  L2 rescale), so it is invariant to translation and to a *uniform* scale but
  **not** to an anisotropic one — the pixel aspect ratio must be preserved.
* Output: 52 sigmoid coefficients, ordered as `kBlendshapeNames`
  (`_neutral` first, then the 51 ARKit blendshapes).

## Validation

`engine/tests/face/face_pipeline_test.cpp` compares the C++ output against
`engine/tests/assets/face_golden.txt`, which was produced by the official
MediaPipe Python runtime on `engine/tests/assets/portrait.jpg`:

```
landmark max error 0.142416 px
blendshape max error 0.00452244
```

Both budgets (1 px and 0.02) are enforced by the test, so a regression in any
preprocessing step fails the build.
