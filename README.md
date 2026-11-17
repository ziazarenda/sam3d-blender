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
default, exact match), **Mixamo**, **Rigify (FK)**, **Auto detect** (ignores
case and separators) or **Custom map** (a JSON object).  Shape key names are
matched by name and through a table of common aliases; a custom map is
available too.

### The Rigify preset

A generated Rigify rig puts its deform bones behind a stack of constraints,
so a deform bone cannot be posed directly: the rotation would be overridden
by the mechanism.  The preset therefore drives the controls in front of them.

* The limbs are driven through their **FK controls**, one control per
  anatomical segment (`upper_arm_fk` spans shoulder to wrist, `thigh_fk` spans
  hip to ankle).  `IK_FK` is set to 1.0 on `upper_arm_parent` and
  `thigh_parent`, otherwise the inverse kinematics swallows the pose.
* The spine is driven through both of its layers: the `tweak_spine` controls
  twist the individual bones, the `spine_fk` controls give the spine its
  shape.
* The deltas of the retargeter are relative to the rest orientation of the
  MakeHuman bones, so the extension ships the rest orientations of a
  reference MakeHuman rig (`addon/sam3d_blender/data/makehuman_rest.json`).
  A rig that rests in another pose than MakeHuman - a Rigify human in the
  T-pose - then ends up in the same world orientation as the MakeHuman rig.
  The reference data is written by `tools/export_makehuman_rest.py`.

The MakeHuman preset is unaffected by all of this: it produces the same pose
as before.  The Rigify preset matches the MakeHuman rig to 1.6° on the MPFB2
pair of rigs and to 3.1° on the Rigify human of Blender, which rests in the
T-pose and was off by 23.6° before.

### The Mixamo preset

The **Mixamo** preset drives MPFB2's `Mixamo` and `Mixamo (unity extensions)`
rigs as well as standard `mixamorig:*` FBX imports.  It maps MakeHuman's
two-bone arm and leg segments onto Mixamo's single bones and maps all three
bones of every thumb, index, middle, ring and pinky chain.  The 52 core
Mixamo bones are driven; the Unity-only root, breast, face and buttock bones
stay at rest.

Assigning an armature whose bones use the `mixamorig:` namespace selects the
preset automatically.  The `Auto detect` preset does the same at pose time.

Mixamo's horizontal T-pose and the Unity extension's A-pose are aligned from
the MakeHuman source chords.  The source supplies the bone direction while
the target keeps its own roll convention, so the existing target-roll
preservation is unchanged.  The headless Blender test drives all 52 core
bones on both variants and verifies every chord and the elbow/knee bend axes
within 2°.  The captured MPFB2 hierarchy and rest coordinates live in
`addon/tests/assets/mpfb2_mixamo_rigs.json` and can be regenerated headlessly
with `tools/dump_mpfb_mixamo_rigs.py`.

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
pixi run test          # 23 ctest suites: engine, CLI and extension
pixi run test-extension   # rig presets and the blendshape alias table
pixi run test-blender     # applies a real pose to a rig inside Blender
pixi run test-mixamo      # drives MPFB2's Mixamo and Mixamo Unity rigs
```

The Blender integration test builds an armature from the pose's own bone
hierarchy, applies the pose and checks that the accumulated world rotations
reproduce the ones the retargeter produced.  It runs against the captured
fixtures in `addon/tests/assets/`, so it does not need the model bundle.

