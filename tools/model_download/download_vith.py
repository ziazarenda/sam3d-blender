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


def download_file(url: str, dest: Path, expected_bytes: int, expected_sha256: str) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    part = dest.with_suffix(dest.suffix + ".part")
    req = urllib.request.Request(url, headers={"User-Agent": "sam3d-makehuman-downloader/1.0"})

    hasher = hashlib.sha256()
    total = 0
    last_pct = -1

    try:
        with urllib.request.urlopen(req, timeout=60) as resp, part.open("wb") as out:
            while chunk := resp.read(1024 * 1024):
                out.write(chunk)
                hasher.update(chunk)
                total += len(chunk)
                if expected_bytes > 0:
                    pct = int((total * 100) // expected_bytes)
                    if pct >= last_pct + 10 or total == expected_bytes:
                        last_pct = pct
                        mb = total / (1024 * 1024)
                        exp_mb = expected_bytes / (1024 * 1024)
                        print(f"    {pct:3d}% ({mb:.1f} / {exp_mb:.1f} MiB)", flush=True)
    except urllib.error.URLError as exc:
        if part.exists():
            part.unlink()
        raise RuntimeError(f"Download failed for {url}: {exc}") from exc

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

    manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
    graphs = manifest["graphs"]
    if args.scope == "body":
        graphs = [g for g in graphs if g["role"] in BODY_ROLES]

    items = [
        (g["path"], int(g["bytes"]), g["sha256"], g["role"]) for g in graphs
    ] + [
        (a["path"], int(a["bytes"]), a["sha256"], "artifact") for a in manifest["artifacts"]
    ]

    total_bytes = sum(b for _, b, _, _ in items)
    print(
        f"Bundle scope={args.scope}: {len(items)} files, "
        f"{total_bytes / (1024 * 1024):.2f} MiB total -> {args.dest}"
    )

    for rel_path, expected_bytes, expected_sha256, label in items:
        dest = args.dest / rel_path
        url = f"https://huggingface.co/{args.repo}/resolve/{args.revision}/{args.subdir}/{rel_path}"

        if verify_existing(dest, expected_bytes, expected_sha256):
            print(f"[OK]   {rel_path} ({label})")
            continue

        if args.dry_run:
            print(f"[PLAN] {rel_path} ({expected_bytes / (1024 * 1024):.2f} MiB) <- {url}")
            continue

        print(f"[GET]  {rel_path} ({label})")
        download_file(url, dest, expected_bytes, expected_sha256)

    print("Done.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
