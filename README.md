# sam3d-blender

A self-contained C++20 / ONNX Runtime engine that drives Blender with pose and
face capture.  The engine is a separate process (`sam3d-cli`) that the Blender
Extension talks to over a subprocess pipe, so no ONNX Runtime, CUDA or Python
ABI ever lands inside Blender's own interpreter.

```
engine/     C++20 engine: inference, SAM 3D Body, MediaPipe face pipeline
addon/      Blender Extension (runtime Python, lives entirely inside addon/)
models/     downloaded model weights (git-ignored)
tools/      offline helper scripts (model download)
docs/       the exact numerical contracts the engine implements
```

## Build and test

```fish
pixi run configure        # cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release
pixi run build            # build/sam3d-cli
pixi run test             # ctest

pixi run -e cuda configure-cuda
pixi run -e cuda build-cuda
pixi run -e cuda test-cuda
```

## Using the engine

```fish
pixi run face <image>                       # face detection + landmarks + blendshapes
pixi run face-cuda <image>                  # same, forced onto the CUDA provider
pixi run face <image> --landmarks           # include the 478 landmarks in the JSON
pixi run face <image> --out result.json     # write the JSON payload to a file
```

The JSON payload contains the detection box, the 478 landmarks in image pixel
coordinates and the 52 ARKit blendshape coefficients.

## Model download

```fish
pixi run download-detector   # models/detectors/yolox_s.onnx
pixi run download-face       # models/face-landmarker/*
pixi run download-body       # models/sam3d-body-vith/ (body only)
pixi run download-full       # models/sam3d-body-vith/ (body + hands)
```

## Contracts

* [`docs/FACE_PIPELINE.md`](docs/FACE_PIPELINE.md) — the MediaPipe face
  pipeline: letterbox, SSD anchors, box decoding, RoI rotation, landmark
  projection and the blendshape subset.  Validated against the official
  MediaPipe runtime to 0.14 px / 0.005 blendshape error.
