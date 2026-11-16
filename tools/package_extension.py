#!/usr/bin/env python3
"""Package the Blender extension into an installable zip.

Blender 4.2+ installs extensions from a zip archive that contains the
add-on package directory at the top level:

    sam3d_blender/
        blender_manifest.toml
        __init__.py
        ...

Usage:
    pixi run package-extension
    pixi run package-extension -- --out dist
"""

from __future__ import annotations

import argparse
import json
import pathlib
import re
import shutil
import sys
import tempfile
import zipfile

ROOT = pathlib.Path(__file__).resolve().parents[1]
PACKAGE = ROOT / "addon" / "sam3d_blender"
MANIFEST = PACKAGE / "blender_manifest.toml"

# Written next to the package so the installed extension knows where the
# engine checkout, the models and the built binary live.
CONFIG_NAME = "sam3d_blender.json"


def manifest_version() -> str:
    text = MANIFEST.read_text(encoding="utf-8")
    match = re.search(r'^version\s*=\s*"([^"]+)"', text, re.MULTILINE)
    if not match:
        raise SystemExit("Cannot find the version in blender_manifest.toml")
    return match.group(1)


def manifest_id() -> str:
    text = MANIFEST.read_text(encoding="utf-8")
    match = re.search(r'^id\s*=\s*"([^"]+)"', text, re.MULTILINE)
    return match.group(1) if match else "sam3d_blender"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", default=str(ROOT / "dist"))
    args = parser.parse_args()

    if not MANIFEST.is_file():
        raise SystemExit(f"Missing {MANIFEST}")

    out_dir = pathlib.Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    version = manifest_version()
    archive = out_dir / f"{manifest_id()}-{version}.zip"

    files = sorted(
        path for path in PACKAGE.rglob("*")
        if path.is_file() and "__pycache__" not in path.parts
    )
    if not files:
        raise SystemExit(f"No files found in {PACKAGE}")

    # Stage the package so the generated configuration does not end up in the
    # source tree.
    with tempfile.TemporaryDirectory(prefix="sam3d_extension_") as staging:
        staged = pathlib.Path(staging) / PACKAGE.name
        staged.mkdir(parents=True)
        for path in files:
            target = staged / path.relative_to(PACKAGE)
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(path, target)

        (staged / CONFIG_NAME).write_text(
            json.dumps({"repo_root": str(ROOT)}, indent=2) + "\n", encoding="utf-8"
        )

        with zipfile.ZipFile(archive, "w", zipfile.ZIP_DEFLATED) as bundle:
            for path in sorted(staged.rglob("*")):
                if path.is_file():
                    bundle.write(path, path.relative_to(staged.parent))

    print(f"Wrote {archive} ({archive.stat().st_size / 1024:.1f} KiB)")
    print(f"Baked repository root: {ROOT}")
    print("Install it in Blender with Edit > Preferences > Add-ons > Install from Disk")
    return 0


if __name__ == "__main__":
    sys.exit(main())
