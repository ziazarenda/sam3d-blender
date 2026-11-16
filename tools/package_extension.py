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
import pathlib
import re
import sys
import zipfile

ROOT = pathlib.Path(__file__).resolve().parents[1]
PACKAGE = ROOT / "addon" / "sam3d_blender"
MANIFEST = PACKAGE / "blender_manifest.toml"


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

    with zipfile.ZipFile(archive, "w", zipfile.ZIP_DEFLATED) as bundle:
        for path in files:
            bundle.write(path, path.relative_to(PACKAGE.parent))

    print(f"Wrote {archive} ({archive.stat().st_size / 1024:.1f} KiB, {len(files)} files)")
    print("Install it in Blender with Edit > Preferences > Add-ons > Install from Disk")
    return 0


if __name__ == "__main__":
    sys.exit(main())
