"""Download and SHA-256 verify the Apache-2.0 YOLOX-S ONNX person detector."""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import urllib.error
import urllib.request
from pathlib import Path

URL = "https://huggingface.co/hr16/yolox-onnx/resolve/main/yolox_s.onnx"
EXPECTED_SHA256 = "c5c2d13e59ae883e6af3b45daea64af4833a4951c92d116ec270d9ddbe998063"
MAX_DOWNLOAD_BYTES = 256 * 1024 * 1024


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while chunk := f.read(1024 * 1024):
            h.update(chunk)
    return h.hexdigest()


def run(
    dest: Path = Path("models/detectors/yolox_s.onnx"),
    manifest: Path = Path("models/detectors/manifest.json"),
) -> int:
    """Downloads the detector into `dest` and writes its manifest.

    Split out of :func:`main` so the Blender extension can call it from its
    "Download models" operator without going through argparse.
    """
    dest = Path(dest)
    manifest = Path(manifest)
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.is_file() and sha256_file(dest).lower() == EXPECTED_SHA256:
        print(f"[OK]   {dest}")
    else:
        part = dest.with_suffix(".onnx.part")
        print(f"[GET]  {dest} <- {URL}")
        req = urllib.request.Request(URL, headers={"User-Agent": "sam3d-downloader/1.0"})
        hasher = hashlib.sha256()
        total = 0
        try:
            with urllib.request.urlopen(req, timeout=60) as resp, part.open("wb") as out:
                while chunk := resp.read(1024 * 1024):
                    total += len(chunk)
                    if total > MAX_DOWNLOAD_BYTES:
                        raise RuntimeError(
                            f"Download for {dest.name} exceeded "
                            f"{MAX_DOWNLOAD_BYTES} bytes"
                        )
                    out.write(chunk)
                    hasher.update(chunk)
        except urllib.error.URLError as exc:
            part.unlink(missing_ok=True)
            raise RuntimeError(f"Download failed: {exc}") from exc
        except Exception:
            part.unlink(missing_ok=True)
            raise

        actual = hasher.hexdigest().lower()
        if actual != EXPECTED_SHA256:
            part.unlink(missing_ok=True)
            raise RuntimeError(f"SHA-256 mismatch: expected {EXPECTED_SHA256}, got {actual}")
        part.replace(dest)
        print(f"[OK]   downloaded {total} bytes")

    data = {
        "schema_version": 1,
        "model": "yolox_s",
        "license": "Apache-2.0",
        "source": "https://huggingface.co/hr16/yolox-onnx",
        "path": dest.name,
        "bytes": dest.stat().st_size,
        "sha256": EXPECTED_SHA256,
        "person_class_id": 0,
    }
    manifest.write_text(json.dumps(data, indent=2) + chr(10), encoding="utf-8")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description="Download YOLOX-S ONNX detector.")
    parser.add_argument("--dest", type=Path, default=Path("models/detectors/yolox_s.onnx"))
    parser.add_argument("--manifest", type=Path, default=Path("models/detectors/manifest.json"))
    args = parser.parse_args()

    return run(dest=args.dest, manifest=args.manifest)


if __name__ == "__main__":
    sys.exit(main())
