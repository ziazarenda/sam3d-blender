"""SHA-256 verified model downloaders (standard library only).

These scripts ship inside the extension so the **Download models** button in
the preferences works on a machine that has never seen the repository, pixi
or a terminal.  They are also usable from the command line through the pixi
tasks, which keep their old defaults:

    pixi run download-full     # body + hands + face
    pixi run download-detector
    pixi run download-face
"""

from __future__ import annotations

import shutil
from pathlib import Path
from typing import Callable

from . import download_detector, download_face, download_vith

__all__ = [
    "BODY_MANIFEST",
    "download_all",
    "download_detector",
    "download_face",
    "download_vith",
]

# The pinned manifest of the SAM 3D Body bundle.  The downloader needs it as
# an input (it carries every file's size and SHA-256) and sam3d-cli needs it
# at inference time, so a copy travels with the extension.
BODY_MANIFEST = Path(__file__).resolve().parent.parent / "data" / "sam3d_body_manifest.json"


def download_all(
    models_root,
    *,
    body_manifest=None,
    progress: Callable[[str], None] | None = None,
) -> None:
    """Downloads the complete model set into `models_root`.

    The folder ends up with the layout ``model_paths()`` expects::

        <models_root>/sam3d-body-vith/{weights,metadata/manifest.json}
        <models_root>/detectors/{yolox_s.onnx,manifest.json}
        <models_root>/face-landmarker/*.onnx

    Already verified files are skipped, so an interrupted download can simply
    be started again.  `progress` is called with the name of each bundle
    ("body", "detector", "face") before it starts.
    """
    root = Path(models_root)
    root.mkdir(parents=True, exist_ok=True)

    if progress:
        progress("body")
    metadata = root / "sam3d-body-vith" / "metadata"
    metadata.mkdir(parents=True, exist_ok=True)
    manifest = metadata / "manifest.json"
    source = Path(body_manifest) if body_manifest else BODY_MANIFEST
    if not manifest.is_file() and source.is_file():
        shutil.copyfile(source, manifest)
    if not manifest.is_file():
        raise RuntimeError(
            f"the SAM 3D Body manifest is missing (looked for {manifest} and {source})"
        )
    download_vith.run(
        dest=root / "sam3d-body-vith" / "weights",
        scope="full",
        manifest=manifest,
    )

    if progress:
        progress("detector")
    download_detector.run(
        dest=root / "detectors" / "yolox_s.onnx",
        manifest=root / "detectors" / "manifest.json",
    )

    if progress:
        progress("face")
    download_face.run(
        dest=root / "face-landmarker",
        manifest=root / "face-landmarker" / "manifest.json",
    )
