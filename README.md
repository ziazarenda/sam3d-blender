# sam3d-blender

A self-contained C++20 / ONNX Runtime engine that drives Blender with pose and
face capture.  The engine is a separate process (`sam3d-cli`) that the Blender
Extension talks to over a subprocess pipe, so no ONNX Runtime, CUDA or Python
ABI ever lands inside Blender's own interpreter.

[sam3d-blender-demo.webm](https://github.com/user-attachments/assets/d0ac7241-3419-4946-9669-a69da5f0e33b)

```
engine/     C++20 engine: inference, SAM 3D Body, MediaPipe face pipeline
addon/      Blender Extension (runtime Python, lives entirely inside addon/)
addon/sam3d_blender/model_download/   SHA-256 verified model downloaders
models/     downloaded model weights (git-ignored)
tools/      offline helper scripts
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

# Packaging builds: same code, but the binary gets an $ORIGIN RPATH so it
# runs from inside the extension zip on any machine.
pixi run configure-portable
pixi run build-portable                 # build-portable/sam3d-cli
pixi run -e cuda configure-portable-cuda
pixi run -e cuda build-portable-cuda    # build-portable-cuda/sam3d-cli
```

## Using the engine

```fish
pixi run face <image>                       # face detection + landmarks + blendshapes
pixi run face-cuda <image>                  # same, forced onto the CUDA provider
pixi run face <image> --landmarks           # include the 478 landmarks in the JSON
pixi run face <image> --out result.json     # write the JSON payload to a file
```

The JSON payload contains the detection box in normalized coordinates (0..1),
the 478 landmarks in image pixel coordinates and the 52 ARKit blendshape
coefficients.

### Body inference

```fish
pixi run infer <image>                      # SAM 3D Body on a still image
pixi run infer <image> --detect             # run the YOLOX person detector first
pixi run infer <image> --hands              # enable the hand branch
pixi run infer <image> --face               # also run the face pipeline
pixi run infer <image> --pose-out pose.json   # default rig bone poses
pixi run infer <image> --mhr-obj scene.obj        # export the MHR mesh
pixi run infer <image> --profile            # print timings
```

`pixi run verify-body` checks the SHA-256 integrity of the body bundle.
`verify-full` verifies the full bundle including the hands, and `pixi run
providers` lists the available ONNX Runtime execution providers.

Run `sam3d-cli --help` for the full option list.


## Blender extension

The extension needs **Blender 4.2 or newer** and is validated on **Blender
5.3**.  The packaging script and the portable zips it builds target **Linux
only**: the staged engine carries an ELF `$ORIGIN` RPATH and the zip ships the
whole `.so` closure.  On Windows and macOS, build and run the engine and the
extension from source with Pixi and CMake instead (`pixi run configure` then
`pixi run build`, then load `addon/sam3d_blender` as a source add-on).

```fish
pixi run configure-portable && pixi run build-portable            # CPU engine
pixi run -e cuda configure-portable-cuda && pixi run -e cuda build-portable-cuda   # GPU engine

pixi run package-extension                    # both zips (CUDA skipped if unbuilt)
pixi run package-extension -- --variant cpu   # CPU only
pixi run package-extension -- --variant cuda  # GPU only
```

Artifacts (each validated with `blender --command extension validate`):

| Zip | Contents |
|---|---|
| `dist/sam3d_blender-0.2.0-cpu.zip` | engine + 59 shared libraries, ~23 MB |
| `dist/sam3d_blender-0.2.0-cuda.zip` | the same + ONNX Runtime CUDA EP, cuBLAS, cuDNN, nvRTC, ~1.6 GB |

The packaging script:

1. finds the portable build (`build-portable[-cuda]/sam3d-cli`) and rejects a
   stale binary whose `--help` has no `--worker`.
2. rewrites the staged binary's RPATH to exactly `$ORIGIN` and scrubs the
   checkout path from bundled libraries (the Pixi/conda GCC driver always
   appends `$CONDA_PREFIX/lib`), so the zip runs on any Linux machine.
3. copies the recursive `ldd` closure into `sam3d_blender/bin/`, plus, for the
   CUDA variant, the libraries ONNX Runtime `dlopen()`s and which `ldd` never
   lists (`libonnxruntime_providers_cuda.so`, cuBLAS, cuDNN, nvRTC).
   `libcuda.so.1` stays out because it comes from the NVIDIA driver.
4. proves the staged bundle with `env -i`: no `LD_LIBRARY_PATH`, no Pixi, and
   every non-system library must resolve *inside* `bin/`.
5. builds the zip with `blender --command extension build` and validates it.

Install the zip through **Edit > Preferences > Add-ons > Install from Disk**,
then open the sidebar in the 3D viewport (**N** panel → **SAM3D** tab).

The extension never loads ONNX Runtime into Blender: it runs `sam3d-cli` in a
subprocess and applies the JSON result.

### Setup (artist quick start)

1. Install the zip (CPU or CUDA) via **Install from Disk**.
2. Open **Edit > Preferences > Add-ons > SAM 3D Blender**.
3. The **Models** box lists the body models, the face models and the detector,
   each with a **Ready** or **Missing** icon.  In a bundled install the engine
   line is omitted because the bundled engine is always found first.
4. Press **Download Missing Models** (~1.8 GB, per-file resumable (skips already verified files) and SHA-256 verified,
   runs inside Blender with no terminal and no Pixi), or set the **Models
   folder** field to a models directory you already have.  A hand-placed face
   bundle needs its `manifest.json` beside the ONNX files so the engine can
   verify them. Pass `--no-verify` (or turn off **Verify model hashes on every
   run**) to skip that check when no manifest is available.

The preferences page is the single place to look:

* **Models**: the **Models folder** field, the three model rows and the
  **Download Missing Models** button.  While a download runs, a progress line
  shows the current phase and **Esc** leaves the download running in the
  background.
* **Runtime**: the **Execution provider** (*Auto* by default, which probes
  `--providers` and looks for an NVIDIA GPU, so a CPU zip on a GPU-less
  machine and a CUDA zip on a GPU machine both work without configuration)
  and the **Worker** row that shows whether the worker is *Loaded* or
  *Unloaded*.  A **Body (ViT-H)** and a **Face** row each report whether that
  model is resident and carry a **Load**/**Unload** button, with a **Load
  All**/**Unload All** toggle below them.  The face sessions load lazily on
  the first face request, so a face-only run never touches the ViT-H model.
* **▸ Advanced / Developer**: a collapsed section with the settings that only
  matter during development.  It holds the **Repository root** of a developer
  checkout, the **Binary** (*Automatic* by default, which prefers the bundled
  engine and falls back to a checkout build, plus `build-cuda`, `build` and
  *Custom*), **Verify model hashes on every run**, the **Timeout**, the
  **Idle unload** minutes and the **Extra CLI args**.

The viewport panel repeats the same status.  When something is missing it
shows a **Setup required** box with **Models Folder**, **Download Models** and
**Preferences** buttons instead of failing silently when you press **Estimate
Pose**.

| Panel | What it does |
|---|---|
| Reference | Picks the reference image, draws the **Reference Preview** and holds the **Person Detection** settings.  Open by default. |
| SAM 3D Body | Groups **Pose Estimation** and **Target Rig** for the body workflow.  Closed by default. |
| SAM 3D Face | Groups **Face Estimation** and **Face Target** for the face workflow.  Closed by default. |
| Engine | Shows the model worker status and opens the preferences.  Closed by default. |

### The two-step workflow

The body workflow lives in the **SAM 3D Body** group and is split into two
deliberate steps:

1. **Estimate Pose**, in **Pose Estimation**, runs SAM 3D Body on the
   reference image.  The inference happens on a worker thread, so Blender
   keeps running and the panel shows a live status with a **Cancel** button.
   The result is *only cached*.  The armature is not touched.  The
   **Estimation Preview** then shows the reference image with the 2D skeleton,
   the joint dots and the person box drawn on top.  The limbs are coloured
   green, yellow or red by the confidence the engine derived for every joint
   (depth, frame and box margins, scaled by the detector score).  The spine is
   not part of the 2D keypoints, so it is projected from the 3D joints of the
   model itself and drawn in the same confidence colours along the back.  The
   **Overlay** switch in the preview header turns the drawing off.
2. **Apply Pose**, in **Target Rig**, puts the cached pose on the selected
   rig.  It never runs the model again, so another rig or another mapping can
   be tried without repeating the inference.  **Reset Pose** clears the rig
   and keeps the cached estimation.

The **SAM 3D Face** group works the same way.  **Estimate Face**, in **Face
Estimation**, runs the MediaPipe pipeline on a worker thread and only caches
the result: the mesh is not touched, and the **Face Preview** shows the face
box and the 478 face landmarks on the reference image.  **Apply Face**, in
**Face Target**, puts the 52 ARKit coefficients on the shape keys of the mesh.
**Reset Face** clears them again and keeps the cached estimation.

The previews are padded into a square canvas with a fully transparent
background, so the photograph is never framed by an opaque border, and they
are drawn large (the icon view is scaled up to 10 and 12 button widths).

The file browser of the image picker offers the formats the engine decodes
(JPEG, PNG, BMP, Targa and Netpbm) plus the formats Blender reads but the
engine does not (WebP, TIFF, OpenEXR and Radiance HDR).  Those are converted
to an 8-bit PNG before the inference, on the main thread because the
conversion needs Blender, and the temporary PNG is removed as soon as the
engine is done with it.  The scene keeps the original file: the previews
show it and the estimation remembers it.

The sidebar keeps a fixed order:

1. **Reference** (open by default): the image picker, the collapsible
   **Reference Preview**, and the collapsible **Person Detection** settings
   (a manual box or the detector thresholds).
2. **SAM 3D Body** (closed by default), with two sub-panels:
   * **Pose Estimation**: the collapsible **Options** (hands, mask offscreen
     bones, root height, flatten hands and feet, keyframes), **Estimate Pose**
     with the live status and **Cancel**, the collapsible **Estimation
     Preview** with its **Overlay** switch and confidence legend, and the
     **Last Estimation Result** card.
   * **Target Rig** (closed by default): **Rig Settings** (armature and
     preset), the custom bone map, **Apply Pose** and **Reset Pose**.
3. **SAM 3D Face** (closed by default), with two sub-panels:
   * **Face Estimation**: the collapsible **Options** (Face Strength and
     keyframes), **Estimate Face** with **Cancel**, and the collapsible
     **Face Preview** with its **Overlay** switch.
   * **Face Target** (closed by default): the mesh picker, the collapsible
     **Shape Key Map**, the ARKit coefficient count, target warnings, **Apply
     Face**, **Reset Face** and the **Last Face Result** card.
4. **Engine** (closed by default): the model worker status with per-model
   **Body (ViT-H)** and **Face** rows (**Load**/**Unload**), a **Load
   All**/**Unload All** toggle and **Stop Worker**, plus the **Preferences**
   shortcut.

Bone names are translated through a rig preset: **Rigify (FK)** (the default)
or **Custom map** (a JSON object).  Shape key names are matched by name and
through a table of common aliases, and a custom map is available too.

### ARKit shape keys

**Apply Face** drives the 52 ARKit blendshape coefficients that the MediaPipe
face pipeline emits onto the shape keys of the **Face Target** mesh.  The
pipeline only produces the coefficients, so any mesh with a matching set of
shape keys can receive them:

1. Add the ARKit blendshapes to the mesh as shape keys and name them with the
   ARKit names (`jawOpen`, `mouthSmileLeft`, `browInnerUp`, ...).  The applier
   matches by name first and then through a table of common aliases
   (`Jaw Open`, `Smile.L`, `Blink_L`, ...), so the exact spelling is not
   required.
2. Pick that mesh as the **Face Target** in the **SAM 3D Face** panel, or leave
   the field empty to fall back to the active object.
3. **Estimate Face** caches the coefficients.  **Apply Face** writes them to
   the shape keys.  A coefficient without a matching key is skipped and
   counted in the report, so a partial set of shape keys still works.

**Face Strength**, in the **Options** box of **Face Estimation**, scales every
coefficient before it is written: `1.0` applies the estimated expression, lower
values soften it and higher values exaggerate it.  The scaled weight is clamped
to the `slider_min` / `slider_max` of each shape key, so an exaggerated value
never leaves a key outside the range its own slider allows.  **Reset Face**
sets the driven keys back to zero and returns **Face Strength** to `1.0`.

A mesh whose shape keys use entirely different names does not have to be
renamed: point the **Shape Key Map** at the names instead (see
[The custom maps](#the-custom-maps)).

### The custom maps

The **Bone map** and the **Shape key map** are JSON objects whose keys are the
names of the source (default rig bones, ARKit blendshapes) and whose values are
the names of the target (rig bones, shape keys).  A value may be a list of
names when several target names follow one source name:

```json
{
  "spine01": "spine",
  "upperarm01.L": ["upperarm01.L", "upperarm02.L"]
}
```

**Open Map** opens a file browser that only shows JSON files.  Once a map is
selected, **Edit File** opens it in your text editor and **Remove** deletes it
from disk after a confirmation.  **New Template** writes a pre-filled JSON
file into the addon maps folder and opens it in Blender's text editor: it
lists every source bone together with the target bone that most likely belongs
to it, and assigns the template to the field at the same time.  The template
is derived from the bones of the selected armature and the shape keys of the
selected mesh, so it is a good starting point for a rig the Rigify preset does
not know.

### The Rigify preset

A generated Rigify rig puts its deform bones behind a stack of constraints,
so a deform bone cannot be posed directly: the rotation would be overridden
by the mechanism.  The preset therefore drives the controls in front of them.

* The limbs are driven through their **FK controls**, one control per
  anatomical segment (`upper_arm_fk` spans shoulder to wrist, `thigh_fk` spans
  hip to ankle).  `IK_FK` is set to 1.0 on `upper_arm_parent` and
  `thigh_parent`, otherwise the inverse kinematics swallows the pose.
* The spine is driven through both of its layers: the `tweak_spine` controls
  twist the individual bones and the `spine_fk` controls give the spine its
  shape.
* The deltas of the retargeter are relative to the rest orientation of the
  source bones, so the extension ships the rest orientations of a reference
  source rig (`addon/sam3d_blender/data/source_rest.json`).  A rig that rests
  in a different pose than the source rig (a Rigify human in the T-pose) then
  ends up in the same world orientation as the source rig.  The reference
  data is written by `tools/export_source_rest.py`.

### One segment, one direction

A rig is free to split an anatomical segment over as many bones as it likes:
the reference source rig has `upperarm01` and `upperarm02`, Rigify has a
single `upper_arm_fk` control.  The retargeter therefore works on *segments*
and not on single bones:

* the source supplies the direction: the chord from the first joint of the
  segment to the last one (the clavicle is the chain `clavicle ->
  shoulder01`, the upper arm is `upperarm01 -> upperarm02`).
* every bone of the segment aims at that chord, so a leader bone and its
  follower bone cannot disagree about where the limb goes.
* when one target control stands for several source bones, it follows the
  predicted chord of the posed chain and not only the rotation of the deepest
  source bone.  This is what lets the Rigify `neck` control follow the full
  `neck01 -> neck02 -> neck03` chain.
* the target keeps its own roll convention, so the rest orientation of the
  target rig is never overwritten.

The result is that the same pose produces the same world-space bone
directions on every rig.  The headless test compares the reference source rig
and Rigify for the same extreme asymmetric pose and requires every limb,
clavicle, spine, neck, head and finger segment to agree within 0.005°, which
is the floating-point noise of the comparison.  It currently reports a maximum
error of 0.00° over 44 segments.  Two more tests run the same comparison on
rigs the add-on did not build by hand.  One generates a real Rigify control
rig from Blender's human metarig and drives its 57 mapped controls and 51
deform bones.  The other drives a Mixamo-style `mixamorig:` skeleton through a
custom JSON map.

### What the presets have in common

The preset was audited against the reference rig:

* **Root height**: the height is measured from the bone whose head *is* the
  pelvis (the source `root`, the Rigify `torso` control, whose head is the
  hip joint) and written into the global control of the rig.  The offset is a
  world space vector: it is rotated into the rest frame of the control and
  through the transform of the armature, so the roll of the control, a
  convention of its rig, never ends up in the offset, and the rig does not
  have to stand on the origin of the file.  A rig built around its hips still
  has a pelvis: the floor of a rig is its own lowest point, not z=0.

  The correction that keeps the character on the floor wins over the height
  when the two disagree.  Blender's Rigify human is 1.8 m tall with its pelvis
  at 1.08 m, so putting its pelvis at the predicted 0.92 m would sink its
  feet 16 cm into the ground.  That character keeps standing on the floor and
  keeps the pelvis height of its own rig.
* **Mask offscreen bones**: the retargeter masks a bone that falls out of the
  frame by writing the rotation of its parent into it.  The add-on leaves such
  a bone alone: it keeps the rest angle it has against its parent on every
  rig.  A rig that splits a segment over several bones falls back to the bones
  of the segment that *were* seen, so a masked shin does not drag the thigh
  with it.
* **Hands**: every finger is a chain of three bones, and the curl and the
  spread of the chains survive the mapping: the world space direction of every
  one of the 30 finger bones is the same on the reference source rig and on
  Rigify.
* **Face**: the blendshapes live on the mesh and not on the armature, so the
  bone preset cannot change them: the same face comes out of every preset.

## Model download

The downloaders live inside the extension
(`addon/sam3d_blender/model_download/`) so the download button can run them
without a checkout.  They are standard library only, SHA-256 verified and
per-file resumable, and they keep their command line interface:

```fish
pixi run download-detector   # models/detectors/yolox_s.onnx
pixi run download-face       # models/face-landmarker/*
pixi run download-body       # models/sam3d-body-vith/ (body only)
pixi run download-full       # models/sam3d-body-vith/ (body + hands)
```

## Contracts

* [`docs/FACE_PIPELINE.md`](docs/FACE_PIPELINE.md) documents the MediaPipe
  face pipeline: letterbox, SSD anchors, box decoding, RoI rotation, landmark
  projection and the blendshape subset.  It is validated against the official
  MediaPipe runtime to 0.14 px / 0.005 blendshape error.

## Tests

```fish
pixi run test          # 26 ctest suites: engine, CLI and extension
pixi run test-extension   # rig presets, retargeting maths, image filters and the worker protocol
pixi run test-blender     # pose and face application, previews, panels, operators and preferences in Blender
python3 addon/tests/test_packaged_extension.py   # the built zip (skips if none)
```

The Blender integration test builds an armature from the pose's own bone
hierarchy, applies the pose and checks that the accumulated world rotations
reproduce the ones the retargeter produced.  It runs against the captured
fixtures in `addon/tests/assets/`, so it does not need the model bundle.

It also checks the Rigify preset against the reference rig that carries the
retargeter's own bone names: the same extreme pose is put on both, and the
world space directions of 44 segments (every limb, every clavicle, both parts
of the spine, the neck, the head and all 30 finger bones) have to agree within
0.005°.  The pelvis has to end up at the same height, and a masked bone has to
keep its rest angle against its parent on every rig.

The same fixture is put on a genuinely generated Rigify control rig.  The test
enables Blender's built-in Rigify add-on, spawns a human metarig, generates the
control rig and drives 57 mapped FK, spine, head and finger controls plus the
`torso` and `hips` globals.  The 51 resulting deform bones have to follow the
reference to 0.005°, the two-bone Rigify neck deform chain has to match the
full `neck01 -> neck02 -> neck03` chain, and no deform constraint may point at
a missing bone.  The generated objects and data blocks are removed again.

A custom map is audited the same way on a Mixamo-style `mixamorig:` skeleton in
a horizontal T-pose.  The rig is rebuilt from explicit rest data with
disconnected spine offsets and distinct bone rolls, and a custom JSON map folds
each source limb segment onto the single Mixamo bone.  The 3 spine, 1 neck,
1 head, 16 limb and 30 finger chains have to agree with the reference within
0.005°, and the hips have to follow the root world rotation.

## License

The engine and the Blender extension are free software: you can redistribute
them and/or modify them under the terms of the GNU General Public License as
published by the Free Software Foundation, either version 3 of the License, or
(at your option) any later version.  See [`LICENSE`](LICENSE) for the full text.

The downloaded model bundles keep their upstream licenses.  The detector and
face landmarker manifests record Apache-2.0, and the body bundle's license is
the one published with its upstream weights.

