#!/usr/bin/env python3
"""Checks that ``sam3d-cli --face`` enforces the manifest hashes.

The face bundle ships a manifest with the pinned byte size and SHA-256 of
every model file.  The one-shot face command must feed those digests into the
pipeline (gated by ``--no-verify``), so a tampered model is rejected.  The
test builds a shim directory that symlinks the real model files next to a
manifest with one corrupted digest and checks:

    * with verification   -> non-zero exit that names the integrity failure
    * with --no-verify    -> the same files load and the face runs

Exit code 77 skips the test when the CLI binary, the model bundle or the
test image is missing.

Usage:
    test_face_integrity.py <sam3d-cli> <face_models_dir> <image>
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import tempfile

# Every file the manifest pins; the model files are what the pipeline opens,
# the rest keep the shim directory faithful to the real bundle.
BUNDLE_FILES = (
    "face_detector.onnx",
    "face_landmarks_detector.onnx",
    "face_blendshapes.onnx",
    "geometry_pipeline_metadata_landmarks.binarypb",
    "LICENSE",
)


def _corrupt_manifest(source: str, destination: str) -> None:
    """Copies `source` to `destination` with the detector digest flipped."""
    with open(source, "r", encoding="utf-8") as handle:
        manifest = json.load(handle)

    for item in manifest.get("files", []):
        if item.get("role") == "face_detector":
            digest = item["sha256"]
            flipped = "1" if digest[0] == "0" else "0"
            item["sha256"] = flipped + digest[1:]
            break
    else:
        raise RuntimeError("the face manifest has no face_detector entry")

    with open(destination, "w", encoding="utf-8") as handle:
        json.dump(manifest, handle, indent=2)


def _run(binary: str, models: str, image: str, *extra: str):
    return subprocess.run(
        [binary, "--face", image, "--face-models", models, *extra],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )


def main(argv) -> int:
    if len(argv) < 4:
        print(
            "usage: test_face_integrity.py <sam3d-cli> <face_models_dir> <image>",
            file=sys.stderr,
        )
        return 2

    binary, face_models, image = argv[1:4]
    manifest_path = os.path.join(face_models, "manifest.json")
    if not os.path.isfile(binary):
        print(f"sam3d-cli not found at {binary}; skipping", file=sys.stderr)
        return 77
    if not os.path.isfile(manifest_path) or not os.path.isfile(image):
        print("the face bundle or test image is unavailable; skipping", file=sys.stderr)
        return 77

    with tempfile.TemporaryDirectory(prefix="sam3d_face_integrity_") as work:
        for name in BUNDLE_FILES:
            # Absolute targets, so a symlink still resolves from the shim dir.
            source = os.path.abspath(os.path.join(face_models, name))
            if not os.path.isfile(source):
                continue
            destination = os.path.join(work, name)
            try:
                os.symlink(source, destination)
            except OSError:
                shutil.copyfile(source, destination)
        _corrupt_manifest(manifest_path, os.path.join(work, "manifest.json"))

        # 1. The corrupted digest must be caught, with an integrity message.
        tampered = _run(binary, work, image)
        if tampered.returncode == 0:
            print(
                "the corrupted face digest was accepted:\n" + tampered.stdout[-2000:],
                file=sys.stderr,
            )
            return 1
        message = (tampered.stderr + tampered.stdout).lower()
        if not any(word in message for word in ("sha-256", "integrity", "mismatch")):
            print(
                "the failure does not mention the integrity check:\n"
                + (tampered.stderr + tampered.stdout)[-2000:],
                file=sys.stderr,
            )
            return 1

        # 2. --no-verify must load the very same files and run the face.
        unchecked = _run(binary, work, image, "--no-verify")
        if unchecked.returncode != 0:
            print(
                f"the --no-verify face run failed with {unchecked.returncode}:\n"
                + (unchecked.stdout + unchecked.stderr)[-2000:],
                file=sys.stderr,
            )
            return 1
        try:
            payload = json.loads(unchecked.stdout)
        except ValueError as exc:
            print(f"--no-verify produced no face document: {exc}", file=sys.stderr)
            return 1
        if not isinstance(payload.get("faces"), list):
            print("--no-verify produced no faces array", file=sys.stderr)
            return 1

    print("face integrity test passed")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
