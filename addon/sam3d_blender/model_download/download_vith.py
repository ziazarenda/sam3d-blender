"""Download and SHA-256 verify the SAM 3D Body ViT-H ONNX bundle."""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import urllib.error
import urllib.request
from pathlib import Path

BODY_ROLES = (
    "backbone",
    "token_initializer.body",
    "decoder.body.layer.0",
    "decoder.body.layer.1",
    "decoder.body.layer.2",
    "decoder.body.layer.3",
    "decoder.body.layer.4",
    "decoder.body.layer.5",
    "decoder.body.final_norm",
    "raw_head.body",
    "keypoint_updater.body",
)

DEFAULT_REPO = "KitsuMate/sam-3d-body-onnx"
DEFAULT_SUBDIR = "onnx/vith"


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while chunk := f.read(1024 * 1024):
            h.update(chunk)
    return h.hexdigest()


def verify_existing(path: Path, expected_bytes: int, expected_sha256: str) -> bool:
    if not path.is_file():
        return False
    if path.stat().st_size != expected_bytes:
        return False
    return sha256_file(path).lower() == expected_sha256.lower()


def safe_target(dest: Path, rel_path: str) -> Path:
    """Resolves a manifest path and rejects escapes from ``dest``."""
    candidate = Path(rel_path)
    if candidate.is_absolute():
        raise RuntimeError(f"manifest path must be relative: {rel_path!r}")
    resolved_dest = dest.resolve()
    target = (resolved_dest / candidate).resolve()
    try:
        target.relative_to(resolved_dest)
    except ValueError as exc:
        raise RuntimeError(
            f"manifest path escapes the destination: {rel_path!r}"
        ) from exc
    return target


def validate_entry(rel_path: str, expected_bytes: int, expected_sha256: str) -> None:
    if expected_bytes <= 0:
        raise RuntimeError(f"manifest entry {rel_path!r} has no byte count")
    if len(expected_sha256) != 64 or any(
        character not in "0123456789abcdefABCDEF"
        for character in expected_sha256
    ):
        raise RuntimeError(f"manifest entry {rel_path!r} has an invalid SHA-256")


def download_file(url: str, dest: Path, expected_bytes: int, expected_sha256: str) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    part = dest.with_suffix(dest.suffix + ".part")
    req = urllib.request.Request(url, headers={"User-Agent": "sam3d-downloader/1.0"})

    hasher = hashlib.sha256()
    total = 0
    last_pct = -1

    try:
        with urllib.request.urlopen(req, timeout=60) as resp, part.open("wb") as out:
            while chunk := resp.read(1024 * 1024):
                total += len(chunk)
                if total > expected_bytes:
                    raise RuntimeError(
                        f"Download for {dest.name} exceeded the expected "
                        f"{expected_bytes} bytes"
                    )
                out.write(chunk)
                hasher.update(chunk)
                if expected_bytes > 0:
                    pct = int((total * 100) // expected_bytes)
                    if pct >= last_pct + 10 or total == expected_bytes:
                        last_pct = pct
                        mb = total / (1024 * 1024)
                        exp_mb = expected_bytes / (1024 * 1024)
                        print(f"    {pct:3d}% ({mb:.1f} / {exp_mb:.1f} MiB)", flush=True)
    except urllib.error.URLError as exc:
        part.unlink(missing_ok=True)
        raise RuntimeError(f"Download failed for {url}: {exc}") from exc
    except Exception:
        part.unlink(missing_ok=True)
        raise

    if total != expected_bytes:
        part.unlink(missing_ok=True)
        raise RuntimeError(
            f"Size mismatch for {dest.name}: expected {expected_bytes} bytes, got {total}"
        )

    actual_hash = hasher.hexdigest().lower()
    if actual_hash != expected_sha256.lower():
        part.unlink(missing_ok=True)
        raise RuntimeError(
            f"SHA-256 mismatch for {dest.name}: expected {expected_sha256}, got {actual_hash}"
        )

    part.replace(dest)


def run(
    dest=Path("models/sam3d-body-vith/weights"),
    scope: str = "body",
    manifest=Path("models/sam3d-body-vith/metadata/manifest.json"),
    repo: str = DEFAULT_REPO,
    revision: str = "main",
    subdir: str = DEFAULT_SUBDIR,
    dry_run: bool = False,
) -> int:
    """Downloads the pinned bundle into `dest`.

    Split out of :func:`main` so the Blender extension can call it from its
    "Download models" operator without going through argparse.
    """
    manifest = Path(manifest)
    dest = Path(dest)
    data = json.loads(manifest.read_text(encoding="utf-8"))
    graphs = data["graphs"]
    if scope == "body":
        graphs = [g for g in graphs if g["role"] in BODY_ROLES]

    items = [
        (g["path"], int(g["bytes"]), g["sha256"], g["role"]) for g in graphs
    ] + [
        (a["path"], int(a["bytes"]), a["sha256"], "artifact") for a in data["artifacts"]
    ]

    total_bytes = sum(b for _, b, _, _ in items)
    print(
        f"Bundle scope={scope}: {len(items)} files, "
        f"{total_bytes / (1024 * 1024):.2f} MiB total -> {dest}"
    )

    for rel_path, expected_bytes, expected_sha256, label in items:
        validate_entry(rel_path, expected_bytes, expected_sha256)
        target = safe_target(dest, rel_path)
        url = f"https://huggingface.co/{repo}/resolve/{revision}/{subdir}/{rel_path}"

        if verify_existing(target, expected_bytes, expected_sha256):
            print(f"[OK]   {rel_path} ({label})")
            continue

        if dry_run:
            print(f"[PLAN] {rel_path} ({expected_bytes / (1024 * 1024):.2f} MiB) <- {url}")
            continue

        print(f"[GET]  {rel_path} ({label})")
        download_file(url, target, expected_bytes, expected_sha256)

    print("Done.")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description="Download pinned ViT-H ONNX & MHR files.")
    parser.add_argument(
        "--manifest",
        type=Path,
        default=Path("models/sam3d-body-vith/metadata/manifest.json"),
    )
    parser.add_argument(
        "--dest",
        type=Path,
        default=Path("models/sam3d-body-vith/weights"),
    )
    parser.add_argument(
        "--scope",
        choices=("body", "full"),
        default="body",
        help="body = 11 body graphs + 4 MHR artifacts; full = all 22 graphs + 4 MHR artifacts",
    )
    parser.add_argument("--repo", default=DEFAULT_REPO)
    parser.add_argument("--revision", default="main")
    parser.add_argument("--subdir", default=DEFAULT_SUBDIR)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    return run(
        dest=args.dest,
        scope=args.scope,
        manifest=args.manifest,
        repo=args.repo,
        revision=args.revision,
        subdir=args.subdir,
        dry_run=args.dry_run,
    )


if __name__ == "__main__":
    sys.exit(main())
