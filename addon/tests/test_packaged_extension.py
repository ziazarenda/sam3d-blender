#!/usr/bin/env python3
"""End-to-end check of a packaged extension zip.

Extracts ``dist/sam3d_blender-*.zip`` into a temporary directory, loads the
add-on from there and asserts that:

* the bundled engine is discovered without any repository checkout,
* ``describe_setup()`` reports the binary as ``bundled`` and finds the
  models through the preferences (or reports them missing cleanly),
* the engine actually starts in a pristine environment (``env -i``),
* the persistent worker answers a ping.

Skips (exit 77) when no zip has been built yet - run
``pixi run package-extension`` first.

Run with:
    python3 addon/tests/test_packaged_extension.py
"""

from __future__ import annotations

import json
import os
import pathlib
import subprocess
import sys
import tempfile
import zipfile

import importlib.util

REPO = pathlib.Path(__file__).resolve().parents[2]
DIST = REPO / "dist"

# The leak markers must be exactly the ones the packager scrubs, so they are
# derived from the same helper rather than hardcoded to this machine.
sys.path.insert(0, str(REPO / "tools"))
import package_extension  # noqa: E402 - after REPO is known

FAILURES: list[str] = []


def check(condition: bool, message: str) -> None:
    if not condition:
        FAILURES.append(message)


def find_zip() -> pathlib.Path | None:
    zips = sorted(DIST.glob("sam3d_blender-*.zip"), key=lambda p: p.stat().st_mtime)
    return zips[-1] if zips else None


class _FakePreferences:
    """The minimum surface cli.py reads from the preferences."""

    repo_root = ""
    models_root = ""
    executable = "auto"
    custom_executable = ""
    provider = "auto"
    verify_hashes = True
    timeout = 180
    extra_args = ""


def main() -> int:
    archive = find_zip()
    if archive is None:
        print("No package in dist/ - run `pixi run package-extension` first.")
        return 77

    with tempfile.TemporaryDirectory(prefix="sam3d_packaged_") as temp:
        root = pathlib.Path(temp)
        with zipfile.ZipFile(archive) as bundle:
            bundle.extractall(root)

        # Two layouts exist: plain zipfile puts the package directory first,
        # `blender --command extension build` writes the manifest at the
        # archive root (Blender creates the package directory on install).
        if (root / "sam3d_blender" / "blender_manifest.toml").is_file():
            package = root / "sam3d_blender"
        elif (root / "blender_manifest.toml").is_file():
            package = root
        else:
            print(f"FAIL: {archive.name} contains no blender_manifest.toml")
            return 1

        # A release zip must not contain the build machine's checkout path.
        # Development zips intentionally keep repo_root in the config JSON.
        config = package / "sam3d_blender.json"
        release = False
        if config.is_file():
            release = "repo_root" not in json.loads(config.read_text(encoding="utf-8"))
        if release:
            leaks = []
            for path in root.rglob("*"):
                if not path.is_file():
                    continue
                data = path.read_bytes()
                for marker in package_extension.local_path_markers():
                    if marker in data:
                        leaks.append(
                            f"{path.relative_to(root)}: "
                            f"{marker.decode('utf-8', 'replace')}"
                        )
                        break
            check(
                not leaks,
                "release zip leaks local build paths: " + "; ".join(leaks),
            )

        check(
            (package / "LICENSE").is_file(),
            "the package does not include the license text",
        )

        binary = package / "bin" / "sam3d-cli"
        check(binary.is_file(), f"the bundled engine is missing ({binary})")
        if not binary.is_file():
            print("\n".join(FAILURES))
            return 1

        libraries = list((package / "bin").glob("lib*.so*"))
        check(
            len(libraries) >= 10,
            f"only {len(libraries)} shared libraries were bundled",
        )

        # Load cli.py from the extracted package on its own: the package
        # __init__ imports bpy, which only exists inside Blender.
        spec = importlib.util.spec_from_file_location(
            "packaged_cli", package / "cli.py"
        )
        cli = importlib.util.module_from_spec(spec)
        sys.modules["packaged_cli"] = cli
        spec.loader.exec_module(cli)

        prefs = _FakePreferences()
        status = cli.describe_setup(prefs)
        check(status["binary_ok"], "describe_setup does not see the bundled engine")
        check(
            status["binary_source"] == "bundled",
            f"binary_source is {status['binary_source']!r}, expected 'bundled'",
        )
        check(
            os.path.realpath(status["binary"]) == os.path.realpath(str(binary)),
            f"describe_setup resolved {status['binary']} instead of the bundle",
        )

        # The engine must start with an empty environment: no LD_LIBRARY_PATH,
        # no CONDA_PREFIX, no repository on the machine at all.
        completed = subprocess.run(
            ["env", "-i", str(binary), "--providers"],
            capture_output=True,
            text=True,
            timeout=120,
        )
        check(
            completed.returncode == 0,
            "the bundled engine failed in a clean environment: "
            + (completed.stderr or completed.stdout),
        )
        check(
            "ExecutionProvider" in (completed.stdout + completed.stderr),
            "--providers printed no execution provider",
        )

        # The worker protocol the extension depends on must be present.
        worker = subprocess.run(
            [str(binary), "--help"],
            capture_output=True,
            text=True,
            timeout=60,
        )
        check(
            "--worker" in (worker.stdout + worker.stderr),
            "the bundled engine has no --worker command",
        )

        # A live worker needs the model bundle, which is deliberately not in
        # the zip; prove the protocol when a models folder is discoverable
        # (the baked checkout root on a dev machine) and skip it otherwise.
        if status["bundle_ok"]:
            request = json.dumps({"id": 1, "op": "ping"}) + "\n"
            try:
                ping = subprocess.run(
                    [
                        "env",
                        "-i",
                        str(binary),
                        "--worker",
                        "--model-dir",
                        status["bundle"],
                        "--manifest",
                        os.path.join(
                            status["models_root"],
                            "sam3d-body-vith",
                            "metadata",
                            "manifest.json",
                        ),
                    ],
                    input=request,
                    capture_output=True,
                    text=True,
                    timeout=300,
                    cwd=str(package),
                )
                lines = [
                    json.loads(line)
                    for line in (ping.stdout or "").splitlines()
                    if line.strip().startswith("{")
                ]
                payload = next(
                    (entry for entry in lines if entry.get("op") == "pong"), {}
                )
                check(
                    payload.get("ok") is True,
                    f"worker ping answered {payload!r} "
                    f"(stderr: {(ping.stderr or '')[:300]})",
                )
            except (subprocess.SubprocessError, json.JSONDecodeError) as exc:
                check(False, f"the worker did not answer a ping: {exc}")

        # The downloaders travel with the extension.
        downloader = package / "sam3d_blender" / "model_download"
        if not downloader.is_dir():
            downloader = package / "model_download"
        check(downloader.is_dir(), "the model downloaders are not in the package")
        check(
            (downloader / "__init__.py").is_file(),
            "model_download/__init__.py is missing",
        )

        # The baked configuration must name the bundled binary.
        config = package / "sam3d_blender.json"
        if config.is_file():
            data = json.loads(config.read_text(encoding="utf-8"))
            check(
                data.get("binary") == "bin/sam3d-cli",
                f"sam3d_blender.json says binary={data.get('binary')!r}",
            )

        # Simulate a fresh artist machine: no checkout is discoverable, so
        # the status must still resolve the engine from the bundle and report
        # the missing models with actionable advice instead of crashing.
        real_candidates = cli.candidate_roots
        cli.candidate_roots = lambda: []
        try:
            fresh = cli.describe_setup(prefs)
            problems = cli.setup_problems(prefs)
        finally:
            cli.candidate_roots = real_candidates

        check(
            fresh["binary_ok"] and fresh["binary_source"] == "bundled",
            "without a checkout the bundled engine is not discovered",
        )
        check(
            fresh["models_root"] == "",
            f"without a checkout models_root is {fresh['models_root']!r}, expected ''",
        )
        check(
            not fresh["bundle_ok"],
            "the models are reported present although nothing is configured",
        )
        check(
            any("model" in problem.lower() for problem in problems),
            "missing models are not reported: " + " | ".join(problems),
        )

    if FAILURES:
        for failure in FAILURES:
            print(f"FAIL: {failure}")
        return 1

    print(f"Packaged extension test passed ({archive.name})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
