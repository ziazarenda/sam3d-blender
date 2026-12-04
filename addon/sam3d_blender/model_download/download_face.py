# Download and SHA-256 verify the MediaPipe Face Landmarker ONNX bundle.
#
# Source:   https://huggingface.co/thedemons/mirayu-models (mediapipe-face-landmarker/)
# Upstream: Google face_landmarker.task (float16 v1), TFLite -> ONNX via tf2onnx.
# License:  Apache-2.0 for both Google task bundle and this conversion.
#
# The three ONNX files are git-lfs objects, so the Hub-published LFS oid is the
# SHA-256 of the file content and is pinned here in source. The .binarypb and
# LICENSE are not LFS, so their hash is only known after a first fetch: on that
# run the script prints the value to paste into PINNED and exits non-zero, so no
# manifest is ever written from an unverified download.
#
# Byte-for-byte reproducibility note: tf2onnx does not emit identical bytes
# across runs (generated constant names and folding order vary), and Google
# neither recommends nor supports TFLite -> ONNX conversion. These pins lock
# the published files of this conversion; they are not an upstream guarantee.

import argparse
import hashlib
import json
import sys
import urllib.error
import urllib.request
from pathlib import Path

REPO = "thedemons/mirayu-models"
SUBDIR = "mediapipe-face-landmarker"
RESOLVE = "https://huggingface.co/" + REPO + "/resolve/main/" + SUBDIR + "/"
API_REPO = "https://huggingface.co/api/models/" + REPO

PINNED = {
    "face_detector.onnx":
        "ae85f12fcbf9ca421044fe3f20977799b10ff409860299f0a60d34241945eb7b",
    "face_landmarks_detector.onnx":
        "de2cda3bdaab8ba37d8f1236a7091c301c1cff4dd0460f5b43c03df042c6d9c0",
    "face_blendshapes.onnx":
        "24ce8a9c501db3d2c6d32958d1b9d867d3b15de3de3a896cdc8d28641b30b608",
    "geometry_pipeline_metadata_landmarks.binarypb": "bdbcda96dfcb7da883da124aaa2c55dee49770d934f0fcc71747f8c21bdc75b4",
    "LICENSE": "8707eef0533987efc5b155d64761eeb6e20793f50b9bd1a68dad1cf4719d0ed8",
}

ROLES = {
    "face_detector.onnx": "face_detector",
    "face_landmarks_detector.onnx": "face_landmarks",
    "face_blendshapes.onnx": "face_blendshapes",
    "geometry_pipeline_metadata_landmarks.binarypb": "landmark_subset_metadata",
    "LICENSE": "license",
}


def sha256_file(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            chunk = f.read(1024 * 1024)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def safe_target(dest, name):
    """Resolves a bundle file name and rejects escapes from ``dest``."""
    candidate = Path(name)
    if candidate.is_absolute():
        raise RuntimeError("bundle path must be relative: " + repr(name))
    resolved_dest = Path(dest).resolve()
    target = (resolved_dest / candidate).resolve()
    try:
        target.relative_to(resolved_dest)
    except ValueError as exc:
        raise RuntimeError("bundle path escapes the destination: " + repr(name)) from exc
    return target


MAX_DOWNLOAD_BYTES = 512 * 1024 * 1024


def fetch(url, dest, expected_bytes, expected_sha256=None):
    dest.parent.mkdir(parents=True, exist_ok=True)
    part = dest.with_suffix(dest.suffix + ".part")
    req = urllib.request.Request(url, headers={"User-Agent": "sam3d-downloader/1.0"})
    hasher = hashlib.sha256()
    total = 0
    last_pct = -1

    try:
        with urllib.request.urlopen(req, timeout=60) as resp, part.open("wb") as out:
            while True:
                chunk = resp.read(1024 * 1024)
                if not chunk:
                    break
                total += len(chunk)
                if total > MAX_DOWNLOAD_BYTES:
                    raise RuntimeError(
                        "Download for " + dest.name + " exceeded "
                        + str(MAX_DOWNLOAD_BYTES) + " bytes"
                    )
                out.write(chunk)
                hasher.update(chunk)
                if expected_bytes > 0:
                    pct = int((total * 100) // expected_bytes)
                    if pct >= last_pct + 25:
                        last_pct = pct
                        print("    " + str(pct) + "% (" + str(total) + " bytes)", flush=True)
    except urllib.error.URLError as exc:
        part.unlink(missing_ok=True)
        raise RuntimeError(f"Download failed for {url}: {exc}") from exc
    except Exception:
        part.unlink(missing_ok=True)
        raise

    actual = hasher.hexdigest()
    if expected_sha256 is not None and actual.lower() != expected_sha256.lower():
        part.unlink(missing_ok=True)
        raise RuntimeError(
            "SHA-256 mismatch for " + dest.name + ": expected "
            + expected_sha256 + ", got " + actual
        )
    part.replace(dest)
    return total, actual


def repo_revision():
    try:
        with urllib.request.urlopen(API_REPO, timeout=30) as resp:
            return json.load(resp).get("sha") or "unknown"
    except Exception:
        return "unknown"


def run(
    dest: Path = Path("models/face-landmarker"),
    manifest: Path = Path("models/face-landmarker/manifest.json"),
) -> int:
    """Downloads the face landmarker bundle into `dest` and writes its manifest.

    Split out of :func:`main` so the Blender extension can call it from its
    "Download models" operator without going through argparse.
    """
    dest = Path(dest)
    manifest = Path(manifest)

    revision = repo_revision()
    print("Bundle: " + SUBDIR + " @ " + REPO + " revision " + revision)

    entries = []
    unpinned = []

    for name, pin in PINNED.items():
        target = safe_target(dest, name)
        url = RESOLVE + name

        if target.is_file() and pin is not None and sha256_file(target) == pin:
            print("[OK]   " + name)
        else:
            print("[GET]  " + name)
            total, actual = fetch(url, target, 0, pin)
            if pin is None:
                print("       computed sha256 " + actual)
                unpinned.append((name, actual, total))

        size = target.stat().st_size
        digest = pin if pin is not None else sha256_file(target)
        entries.append({
            "path": name,
            "bytes": size,
            "sha256": digest,
            "role": ROLES[name],
        })

    data = {
        "schema_version": 1,
        "model": "mediapipe_face_landmarker",
        "license": "Apache-2.0",
        "source": "https://huggingface.co/" + REPO,
        "subdir": SUBDIR,
        "revision": revision,
        "upstream": "Google face_landmarker.task (float16 v1), TFLite to ONNX via tf2onnx; "
                    "Google neither recommends nor supports ONNX conversion of this bundle",
        "files": entries,
    }
    manifest.parent.mkdir(parents=True, exist_ok=True)
    manifest.write_text(json.dumps(data, indent=2) + chr(10))

    if unpinned:
        print()
        print("NOTE: manifest written, but these files are not reproducible from source yet.")
        for name, digest, total in unpinned:
            print("  " + name + "  bytes=" + str(total) + "  sha256=" + digest)
        return 1

    print("Done.")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description="Download the MediaPipe face landmarker ONNX bundle.")
    parser.add_argument("--dest", type=Path, default=Path("models/face-landmarker"))
    parser.add_argument("--manifest", type=Path, default=Path("models/face-landmarker/manifest.json"))
    args = parser.parse_args()

    return run(dest=args.dest, manifest=args.manifest)


if __name__ == "__main__":
    sys.exit(main())
