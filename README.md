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

### Body inference

```fish
pixi run infer <image>                      # SAM 3D Body on a still image
pixi run infer <image> --detect             # run the YOLOX person detector first
pixi run infer <image> --hands              # enable the hand branch
pixi run infer <image> --face               # also run the face pipeline
pixi run infer <image> --makehuman-out mh.json   # MakeHuman / MPFB2 bone poses
pixi run infer <image> --mhr-obj scene.obj        # export the MHR mesh
pixi run infer <image> --profile            # print timings
```

`pixi run verify` checks the SHA-256 integrity of the downloaded model bundle
and `pixi run providers` lists the available ONNX Runtime execution providers.

Run `sam3d-cli --help` for the full option list.


## Blender extension

```fish
pixi run package-extension      # writes dist/sam3d_blender-<version>.zip
```

Install the zip through **Edit > Preferences > Add-ons > Install from Disk**,
then open the sidebar in the 3D viewport (**N** panel → **SAM3D** tab).

The extension never loads ONNX Runtime into Blender: it runs `sam3d-cli` in a
subprocess and applies the JSON result.

### Setup

Everything the extension needs lives in the `sam3d-blender` checkout: the
built `sam3d-cli` binary and the `models/` directory.  The packaged zip bakes
the path of the checkout it was built from into
`sam3d_blender/sam3d_blender.json`, so the extension finds it on its own.
Open the extension preferences to confirm:

* **Edit > Preferences > Add-ons > SAM 3D Blender**

The page shows a live status for the binary, the body bundle and the face
models, and lists what is still missing.  **Auto-detect** searches the usual
places for the checkout if the baked path is wrong, and the repository root
can always be set by hand.

The viewport panel repeats the same status: when something is missing it
shows a **Setup required** box with a **Setup** button instead of failing
silently when you press *Estimate pose*.

| Panel | What it does |
|---|---|
| SAM 3D Pose | Runs SAM 3D Body and applies the result to the armature |
| SAM 3D Face | Runs the MediaPipe face pipeline and applies the 52 ARKit blendshapes |

Bone names are translated through a rig preset: **MakeHuman / MPFB2** (the
default, exact match), **Rigify (FK)**, **Auto detect** (ignores case and
separators) or **Custom map** (a JSON object).  Shape key names are matched by
name and through a table of common aliases; a custom map is available too.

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

## Tests

```fish
pixi run test          # 22 ctest suites: engine, CLI and extension
pixi run test-extension   # rig presets and the blendshape alias table
pixi run test-blender     # applies a real pose to a rig inside Blender
```

The Blender integration test builds an armature from the pose's own bone
hierarchy, applies the pose and checks that the accumulated world rotations
reproduce the ones the retargeter produced.  It runs against the captured
fixtures in `addon/tests/assets/`, so it does not need the model bundle.

