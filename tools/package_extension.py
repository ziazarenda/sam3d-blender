#!/usr/bin/env python3
"""Package the Blender extension into an installable, self-contained zip.

Blender 4.2+ installs extensions from a zip archive that contains the
add-on package directory at the top level:

    sam3d_blender/
        blender_manifest.toml
        __init__.py
        bin/
            sam3d-cli
            libonnxruntime.so.1
            ...

This script bundles the engine binary plus every non-system shared library it
needs into ``sam3d_blender/bin/`` and verifies the result runs in a pristine
environment (no Pixi, no LD_LIBRARY_PATH), so an artist can install the zip
into Blender and go.

The script and the self-contained portable zip it produces target **Linux
only**: the staged binary carries an ELF ``$ORIGIN`` RPATH and the bundle
ships the whole ``.so`` closure.  Windows and macOS build and run the engine
and the extension from source with Pixi/CMake instead (``pixi run configure``
and ``pixi run build``).  Running this script on another platform fails early
with a clear message.

Usage:
    pixi run package-extension                  # CPU + CUDA zips (if built)
    pixi run package-extension -- --variant cpu
    pixi run package-extension -- --variant cuda --with-cuda-runtime
    pixi run package-extension -- --no-blender-build

Requirements:
    * Linux (the ELF $ORIGIN RPATH and the .so closure are Linux specific)
    * a portable build tree:  pixi run build-portable   (or build-portable-cuda)
      configured with -DSAM3D_PORTABLE=ON so the binary carries an $ORIGIN RPATH
    * Blender 4.2+ on PATH for `blender --command extension build|validate`
      (falls back to plain zipfile with a warning when Blender is missing)
"""

from __future__ import annotations

import argparse
import getpass
import json
import os
import pathlib
import re
import shutil
import struct
import subprocess
import sys
import tempfile
import zipfile

ROOT = pathlib.Path(__file__).resolve().parents[1]
PACKAGE = ROOT / "addon" / "sam3d_blender"
MANIFEST = PACKAGE / "blender_manifest.toml"

# Written next to the package so the installed extension knows where the
# engine checkout, the models and the bundled binary live.
CONFIG_NAME = "sam3d_blender.json"

SYSTEM_LIB_PREFIXES = ("/lib/", "/lib64/", "/usr/lib/", "/usr/lib64/")

# Libraries ONNX Runtime loads with dlopen(), so `ldd` never lists them.
# The CUDA EP needs this set at runtime; libcuda.so.1 comes from the NVIDIA
# driver and libnvcuextend* is optional - neither may ever be bundled.
CUDA_ALWAYS = (
    "libonnxruntime_providers_cuda.so*",
    "libonnxruntime_providers_shared.so*",
    "libcudart.so.12*",
    "libcublas.so.12*",
    "libcublasLt.so.12*",
    "libcudnn.so.9*",
    "libcudnn_graph.so.9*",
    "libcudnn_heuristic.so.9*",
    "libcudnn_ops.so.9*",
    "libcudnn_engines_precompiled.so.9*",
    "libcudnn_engines_runtime_compiled.so.9*",
    "libnvrtc.so.12*",
    "libnvrtc-builtins.so.12*",
)
CUDA_OPTIONAL = (
    "libcudnn_adv.so.9*",
    "libcudnn_cnn.so.9*",
    "libcufft.so*",
    "libcufftw.so*",
    "libcusparse.so*",
    "libcurand.so*",
    "libnvJitLink.so*",
)
CUDA_EXCLUDED = ("libcuda.so*", "libnvcuextend*")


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


# --------------------------------------------------------------------------- #
# Locating and validating the engine binary
# --------------------------------------------------------------------------- #


def candidate_binaries(variant: str) -> list[pathlib.Path]:
    suffix = "-cuda" if variant == "cuda" else ""
    # The portable build tree first (it carries the $ORIGIN RPATH), then the
    # regular tree as a fallback so the error message can explain the fix.
    return [
        ROOT / f"build-portable{suffix}" / "sam3d-cli",
        ROOT / f"build{suffix}" / "sam3d-cli",
    ]


def run_help(binary: pathlib.Path) -> str:
    try:
        completed = subprocess.run(
            [str(binary), "--help"],
            capture_output=True,
            text=True,
            timeout=60,
        )
    except (OSError, subprocess.SubprocessError) as exc:
        raise SystemExit(f"{binary} cannot be executed: {exc}")
    return (completed.stdout or "") + (completed.stderr or "")


def require_current(binary: pathlib.Path) -> None:
    """Rejects binaries older than the persistent-worker feature.

    A stale build silently packages an engine without ``--worker``; the addon
    then falls back per run and the artist loses the model cache.  ``--help``
    is cheap and lists every subcommand.
    """
    text = run_help(binary)
    if "--worker" not in text:
        raise SystemExit(
            f"{binary} is stale (its --help does not list --worker).\n"
            "Rebuild it with `pixi run build-portable`"
            " (or `pixi run -e cuda build-portable-cuda`)."
        )


def rpath_of(binary: pathlib.Path) -> str:
    try:
        completed = subprocess.run(
            ["readelf", "-d", str(binary)], capture_output=True, text=True, timeout=30
        )
    except (OSError, subprocess.SubprocessError):
        return ""
    entries = []
    for line in (completed.stdout or "").splitlines():
        if "RPATH" in line or "RUNPATH" in line:
            entries.append(line.split("[", 1)[-1].rsplit("]", 1)[0])
    return ":".join(entries)


def require_origin_rpath(binary: pathlib.Path) -> None:
    """Warn when the source build was not configured with SAM3D_PORTABLE.

    The packager rewrites the *staged* copy to exactly ``$ORIGIN`` anyway,
    but a portable source build keeps ``ldd`` resolution deterministic while
    the library closure is collected.
    """
    rpath = rpath_of(binary)
    if "$ORIGIN" not in rpath:
        print(
            f"WARNING: {binary} has no $ORIGIN RPATH (found {rpath or '(none)'}); "
            "the packaged copy will still be rewritten, but rebuild it with "
            "`pixi run build-portable` (CMake -DSAM3D_PORTABLE=ON) for a "
            "reproducible bundle.",
            file=sys.stderr,
        )


def _elf_rpath_offsets(data: bytes) -> list[tuple[int, int]]:
    """``(offset, length)`` of every DT_RPATH/DT_RUNPATH string in ELF64 LE."""
    if len(data) < 64 or data[:4] != b"\x7fELF" or data[4] != 2 or data[5] != 1:
        return []
    e_shoff = struct.unpack_from("<Q", data, 0x28)[0]
    e_shentsize = struct.unpack_from("<H", data, 0x3A)[0]
    e_shnum = struct.unpack_from("<H", data, 0x3C)[0]
    e_shstrndx = struct.unpack_from("<H", data, 0x3E)[0]
    if not e_shoff or not e_shnum or e_shstrndx >= e_shnum:
        return []

    sections: list[tuple[int, int, int, int, int]] = []
    for index in range(e_shnum):
        offset = e_shoff + index * e_shentsize
        if offset + 64 > len(data):
            return []
        name, kind = struct.unpack_from("<II", data, offset)
        _addr, file_offset, size = struct.unpack_from("<QQQ", data, offset + 0x10)
        link = struct.unpack_from("<I", data, offset + 0x28)[0]
        sections.append((name, kind, file_offset, size, link))

    shstr = sections[e_shstrndx][2]

    def section_name(name_offset: int) -> str:
        end = data.find(b"\0", shstr + name_offset)
        return data[shstr + name_offset : end].decode("latin1")

    dynamic = next(
        (section for section in sections
         if section[1] == 6 and section_name(section[0]) == ".dynamic"),
        None,
    )
    if dynamic is None:
        return []
    dynstr = sections[dynamic[4]]
    dynamic_offset, dynamic_size = dynamic[2], dynamic[3]
    string_offset = dynstr[2]

    found: list[tuple[int, int]] = []
    for index in range(dynamic_size // 16):
        tag, value = struct.unpack_from("<qQ", data, dynamic_offset + index * 16)
        if tag in (15, 29):  # DT_RPATH, DT_RUNPATH
            start = string_offset + value
            end = data.find(b"\0", start)
            if end >= 0:
                found.append((start, end - start))
    return found


def set_elf_rpath(binary: pathlib.Path, rpath: str = "$ORIGIN") -> None:
    """Rewrites DT_RPATH/DT_RUNPATH in place, without needing patchelf.

    The Pixi/conda GCC driver appends ``-rpath $CONDA_PREFIX/lib`` to every
    link, so even a SAM3D_PORTABLE build ends up with an absolute build path
    after ``$ORIGIN``.  The string table entry is long enough to hold
    ``$ORIGIN``; the remaining bytes are zeroed.
    """
    data = bytearray(binary.read_bytes())
    entries = _elf_rpath_offsets(bytes(data))
    if not entries:
        raise SystemExit(f"{binary} has no DT_RPATH/DT_RUNPATH to rewrite")
    encoded = rpath.encode()
    for start, length in entries:
        if len(encoded) > length:
            raise SystemExit(
                f"{binary}: existing RPATH entry is too short to hold {rpath!r}"
            )
        data[start : start + len(encoded)] = encoded
        data[start + len(encoded) : start + length] = b"\0" * (length - len(encoded))
    binary.write_bytes(bytes(data))


def _neutral_prefix(length: int) -> bytes:
    prefix = b"/opt/conda"
    return (prefix + b"/" * max(0, length - len(prefix)))[:length]


# A local path marker must have at least this many components: "/" and
# "/home" alone are too generic and would match unrelated bytes in every
# bundled library.
_MIN_MARKER_PARTS = 2

# Prefixes that are never a useful marker on their own.
_GENERIC_MARKERS = frozenset(
    {
        "/",
        "/home",
        "/Users",
        "/run",
        "/media",
        "/mnt",
        "/run/media",
        "/opt",
        "/tmp",
        "/var",
    }
)


def _username() -> str:
    try:
        return getpass.getuser()
    except Exception:  # noqa: BLE001 - a broken passwd entry must not crash
        return ""


def _home() -> str:
    try:
        return str(pathlib.Path.home())
    except Exception:  # noqa: BLE001 - HOME is not set on every build machine
        return ""


def local_path_markers() -> list[bytes]:
    """Absolute path prefixes that must never survive into a release bundle.

    The checkout path (``ROOT``) is the primary marker, but the user prefix
    above it leaks too: a bundled library can embed ``/home/<user>`` or a
    removable mount such as ``/run/media/<user>`` even when the full checkout
    path was scrubbed.  Every marker is derived from this machine (``ROOT``,
    ``Path.home()``, ``getpass.getuser()`` and the ancestors of ``ROOT``), so
    nothing is hardcoded, and short or generic prefixes are rejected so an
    unrelated file is never rewritten.  ``SAM3D_LEAK_MARKERS`` (an
    ``os.pathsep`` separated list) adds extra markers for unusual setups.
    """
    user = _username()
    candidates = {str(ROOT), _home()}

    if user:
        for ancestor in ROOT.parents:
            if ancestor.name == user:
                candidates.add(str(ancestor))

    for extra in os.environ.get("SAM3D_LEAK_MARKERS", "").split(os.pathsep):
        extra = extra.strip()
        if extra:
            candidates.add(extra)

    markers = set()
    for candidate in candidates:
        if not candidate or candidate in _GENERIC_MARKERS:
            continue
        if len(pathlib.PurePosixPath(candidate).parts) < _MIN_MARKER_PARTS:
            continue
        markers.add(candidate.encode())
    return sorted(markers)


def scrub_local_paths(root: pathlib.Path) -> list[str]:
    """Removes this checkout's absolute path from every staged file.

    Third-party conda binaries embed the install prefix in ``.rodata``
    (OpenSSL config dirs, assert include paths).  Replace the prefix with a
    same-length neutral path so offsets and string terminators stay intact.
    """
    markers = local_path_markers()
    replacements = [(marker, _neutral_prefix(len(marker))) for marker in markers]
    changed: list[str] = []
    for path in sorted(root.rglob("*")):
        if not path.is_file():
            continue
        data = path.read_bytes()
        updated = data
        for marker, neutral in replacements:
            if marker in updated:
                updated = updated.replace(marker, neutral)
        if updated != data:
            path.write_bytes(updated)
            changed.append(str(path.relative_to(root)))
    return changed


def assert_no_local_paths(root: pathlib.Path) -> None:
    markers = tuple(local_path_markers())
    hits: list[str] = []
    for path in sorted(root.rglob("*")):
        if not path.is_file():
            continue
        data = path.read_bytes()
        for marker in markers:
            if marker in data:
                hits.append(
                    f"{path.relative_to(root)}: "
                    f"{marker.decode('utf-8', 'replace')}"
                )
                break
    if hits:
        raise SystemExit(
            "Refusing to package: local build paths remain in the staged tree:\n  "
            + "\n  ".join(hits)
        )


# --------------------------------------------------------------------------- #
# Collecting the shared libraries
# --------------------------------------------------------------------------- #


def ldd_names(path: pathlib.Path) -> dict[str, str]:
    """``{soname: resolved path}`` for one file, following no further."""
    try:
        completed = subprocess.run(
            ["ldd", str(path)], capture_output=True, text=True, timeout=60
        )
    except (OSError, subprocess.SubprocessError) as exc:
        raise SystemExit(f"ldd {path} failed: {exc}")

    found: dict[str, str] = {}
    missing: list[str] = []
    for line in (completed.stdout or "").splitlines():
        line = line.strip()
        if "=>" not in line:
            continue
        name, _, rest = line.partition("=>")
        name = name.strip()
        rest = rest.split("(")[0].strip()
        if not rest or rest == "not found":
            if name not in ("linux-vdso.so.1",):
                missing.append(name)
            continue
        found[name] = rest
    if missing:
        raise SystemExit(
            f"ldd {path.name} cannot resolve: {', '.join(sorted(set(missing)))}"
        )
    return found


def is_system(path: str) -> bool:
    real = os.path.realpath(path)
    return real.startswith(SYSTEM_LIB_PREFIXES)


def collect_libraries(binary: pathlib.Path) -> dict[str, str]:
    """Recursive ``ldd`` closure of `binary`, minus the system libraries.

    glibc, ld-linux and the like stay on the target machine; everything that
    comes out of the Pixi environment (ONNX Runtime, protobuf, absl, libstdc++
    ...) travels inside the zip.
    """
    closure: dict[str, str] = {}
    queue = [binary]
    seen = {os.path.realpath(binary)}
    while queue:
        current = queue.pop()
        for name, path in ldd_names(current).items():
            if name in closure:
                continue
            real = os.path.realpath(path)
            if is_system(path) or real in seen:
                continue
            closure[name] = path
            seen.add(real)
            queue.append(pathlib.Path(path))
    return closure


def cuda_library_dir() -> pathlib.Path:
    """Where the CUDA runtime libraries live for this checkout."""
    prefix = os.environ.get("CONDA_PREFIX", "")
    if prefix:
        lib = pathlib.Path(prefix, "lib")
        if lib.is_dir() and any(lib.glob("libcudart.so.12*")):
            return lib
    candidate = ROOT / ".pixi" / "envs" / "cuda" / "lib"
    if candidate.is_dir():
        return candidate
    raise SystemExit(
        "Cannot find the CUDA environment libraries; run this through "
        "`pixi run -e cuda ...` or pass --cuda-lib-dir."
    )


def gather_cuda_libraries(
    lib_dir: pathlib.Path, with_optional: bool
) -> dict[str, str]:
    """CUDA runtime libraries that ONNX Runtime dlopen()s (invisible to ldd)."""
    patterns = list(CUDA_ALWAYS)
    if with_optional:
        patterns += CUDA_OPTIONAL
    found: dict[str, str] = {}
    for pattern in patterns:
        if any(part in pattern for part in CUDA_EXCLUDED):
            continue
        for match in sorted(lib_dir.glob(pattern)):
            if match.is_symlink() and not match.exists():
                continue
            # Keep the soname the loader asks for (libcudart.so.12), not the
            # fully versioned file name it resolves to.
            real = match.resolve()
            soname = soname_of(real) or match.name
            if soname not in found:
                found[soname] = str(real)
    if not found:
        raise SystemExit(f"No CUDA libraries matched in {lib_dir}")
    return found


_SONAME_CACHE: dict[str, str] = {}


def soname_of(path: pathlib.Path) -> str:
    key = str(path)
    if key in _SONAME_CACHE:
        return _SONAME_CACHE[key]
    name = ""
    try:
        completed = subprocess.run(
            ["readelf", "-d", key], capture_output=True, text=True, timeout=30
        )
        for line in (completed.stdout or "").splitlines():
            if "SONAME" in line:
                name = line.split("[", 1)[-1].rsplit("]", 1)[0]
                break
    except (OSError, subprocess.SubprocessError):
        pass
    _SONAME_CACHE[key] = name
    return name


def copy_libraries(bin_dir: pathlib.Path, libraries: dict[str, str]) -> int:
    """Copies each library under the soname the loader looks up."""
    total = 0
    for name in sorted(libraries):
        source = pathlib.Path(libraries[name])
        target = bin_dir / name
        if target.exists():
            continue
        shutil.copy2(source, target)
        total += target.stat().st_size
    return total


# --------------------------------------------------------------------------- #
# Verifying the staged package
# --------------------------------------------------------------------------- #


def verify_staged(bin_dir: pathlib.Path) -> None:
    """Proves the staged engine runs with an empty environment.

    ``env -i`` drops LD_LIBRARY_PATH, CONDA_PREFIX and every other crutch, so
    only the binary's own $ORIGIN RPATH can satisfy its dependencies.
    """
    binary = bin_dir / "sam3d-cli"
    binary.chmod(binary.stat().st_mode | 0o755)

    for args in (["--help"], ["--providers"]):
        try:
            completed = subprocess.run(
                ["env", "-i", str(binary), *args],
                capture_output=True,
                text=True,
                timeout=120,
                cwd=str(bin_dir),
            )
        except (OSError, subprocess.SubprocessError) as exc:
            raise SystemExit(f"Verification could not run {binary}: {exc}")
        if completed.returncode != 0:
            raise SystemExit(
                f"`sam3d-cli {' '.join(args)}` failed in a clean environment "
                f"(exit {completed.returncode}):\n"
                f"{completed.stdout}\n{completed.stderr}"
            )

    completed = subprocess.run(
        ["env", "-i", "ldd", str(binary)],
        capture_output=True,
        text=True,
        timeout=60,
    )
    unresolved = [
        line.strip()
        for line in (completed.stdout or "").splitlines()
        if "not found" in line
    ]
    if unresolved:
        raise SystemExit(
            "Libraries still missing in a clean environment:\n  "
            + "\n  ".join(unresolved)
        )

    # The binary's RPATH also lists the build machine's library directory, so
    # `ldd` here would happily fall back to it and hide a library the bundle
    # is missing.  Every non-system library must resolve inside bin/ itself.
    bin_real = os.path.realpath(bin_dir)
    stray = []
    for line in (completed.stdout or "").splitlines():
        if "=>" not in line:
            continue
        _, _, rest = line.partition("=>")
        path = rest.split("(")[0].strip()
        if not path or path.startswith("linux-vdso"):
            continue
        real = os.path.realpath(path)
        if is_system(real):
            continue
        if not real.startswith(bin_real + os.sep):
            stray.append(f"{line.strip()} (expected inside {bin_dir})")
    if stray:
        raise SystemExit(
            "These libraries were resolved outside the bundle, so the zip "
            "would not run on another machine:\n  " + "\n  ".join(stray)
        )


# --------------------------------------------------------------------------- #
# Staging and building the archive
# --------------------------------------------------------------------------- #


def stage_package(
    staged: pathlib.Path,
    binary: pathlib.Path,
    libraries: dict[str, str],
    variant: str,
    include_models: bool,
    release: bool = False,
) -> None:
    if staged.exists():
        shutil.rmtree(staged)
    staged.mkdir(parents=True)

    for path in sorted(PACKAGE.rglob("*")):
        if not path.is_file() or "__pycache__" in path.parts:
            continue
        relative = path.relative_to(PACKAGE)
        # bin/ is regenerated below from the chosen build; never inherit a
        # stale manual copy from the source tree.  maps/ is runtime user data
        # written by the template operators, never part of a release.
        if relative.parts and relative.parts[0] in {"bin", "maps"}:
            continue
        target = staged / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(path, target)

    # The GPL text lives at the repository root; ship it inside the package so
    # recipients of the zip receive the license with the binaries.
    license_file = ROOT / "LICENSE"
    if license_file.is_file():
        shutil.copy2(license_file, staged / "LICENSE")

    bin_dir = staged / "bin"
    bin_dir.mkdir(parents=True, exist_ok=True)
    shutil.copy2(binary, bin_dir / "sam3d-cli")
    (bin_dir / "sam3d-cli").chmod(0o755)
    copy_libraries(bin_dir, libraries)

    if include_models:
        models = ROOT / "models"
        if not models.is_dir():
            raise SystemExit(f"--include-models given but {models} is missing")
        shutil.copytree(
            models, staged / "models", symlinks=True, dirs_exist_ok=True
        )

    config_data = {"binary": "bin/sam3d-cli", "variant": variant}
    if not release:
        config_data["repo_root"] = str(ROOT)
    (staged / CONFIG_NAME).write_text(
        json.dumps(config_data, indent=2)
        + "\n",
        encoding="utf-8",
    )


def build_zip_blender(staged: pathlib.Path, archive: pathlib.Path) -> bool:
    blender = shutil.which("blender")
    if not blender:
        return False
    archive.parent.mkdir(parents=True, exist_ok=True)
    completed = subprocess.run(
        [
            blender,
            "--background",
            "--factory-startup",
            "--quiet",
            "--command",
            "extension",
            "build",
            "--source-dir",
            str(staged),
            "--output-filepath",
            str(archive),
        ],
        capture_output=True,
        text=True,
    )
    if completed.returncode != 0 or not archive.is_file():
        print(completed.stdout)
        print(completed.stderr, file=sys.stderr)
        raise SystemExit("blender --command extension build failed")
    return True


def build_zip_plain(staged: pathlib.Path, archive: pathlib.Path) -> None:
    archive.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(archive, "w", zipfile.ZIP_DEFLATED, compresslevel=6) as bundle:
        for path in sorted(staged.rglob("*")):
            if path.is_file():
                info = zipfile.ZipInfo.from_file(path, path.relative_to(staged.parent))
                # Keep the executable bit: Blender extracts with Python's
                # zipfile, which honours external_attr.
                bundle.writestr(info, path.read_bytes(), compress_type=zipfile.ZIP_DEFLATED)


def validate_zip(archive: pathlib.Path) -> None:
    blender = shutil.which("blender")
    if not blender:
        return
    completed = subprocess.run(
        [
            blender,
            "--background",
            "--factory-startup",
            "--quiet",
            "--command",
            "extension",
            "validate",
            str(archive),
        ],
        capture_output=True,
        text=True,
    )
    if completed.returncode != 0:
        print(completed.stdout)
        print(completed.stderr, file=sys.stderr)
        raise SystemExit(f"blender extension validate failed for {archive}")
    print(f"Validated {archive.name} with blender --command extension validate")


def package(args: argparse.Namespace) -> int:
    if sys.platform != "linux":
        raise SystemExit(
            "tools/package_extension.py produces the self-contained Linux "
            f"bundle only (detected platform: {sys.platform}).\n"
            "The bundle relies on an ELF $ORIGIN RPATH and a Linux .so "
            "closure.  On Windows and macOS, build and run the engine and "
            "the extension from source with Pixi/CMake (`pixi run configure` "
            "and `pixi run build`)."
        )
    if not MANIFEST.is_file():
        raise SystemExit(f"Missing {MANIFEST}")

    version = manifest_version()
    ext_id = manifest_id()
    variants = ["cpu", "cuda"] if args.variant == "both" else [args.variant]

    built = []
    for variant in variants:
        binary = (
            pathlib.Path(args.binary).resolve()
            if args.binary and variant == variants[0]
            else None
        )
        if binary is None:
            for candidate in candidate_binaries(variant):
                if candidate.is_file():
                    binary = candidate
                    break
        if binary is None:
            if variant == "cuda" and args.variant == "both":
                print(
                    f"Skipping the CUDA zip: no build-cuda binary "
                    f"(looked in {candidate_binaries('cuda')[0].parent}).",
                    file=sys.stderr,
                )
                continue
            looked = ", ".join(str(p) for p in candidate_binaries(variant))
            raise SystemExit(
                f"No sam3d-cli binary for the {variant} variant (looked in: "
                f"{looked}).\nBuild it with `pixi run build-portable`"
                " (or `pixi run -e cuda build-portable-cuda`)."
            )

        require_current(binary)
        require_origin_rpath(binary)

        libraries = collect_libraries(binary)
        if variant == "cuda":
            lib_dir = (
                pathlib.Path(args.cuda_lib_dir)
                if args.cuda_lib_dir
                else cuda_library_dir()
            )
            libraries.update(
                gather_cuda_libraries(lib_dir, args.with_cuda_runtime)
            )
            # The CUDA EP is dlopen()ed too; its own dependencies (cuBLAS,
            # cuDNN, ...) must be reachable from the bundle.
            for name in ("libonnxruntime_providers_cuda.so",):
                source = libraries.get(name)
                if source:
                    libraries.update(
                        {
                            k: v
                            for k, v in ldd_names(pathlib.Path(source)).items()
                            if not is_system(v)
                        }
                    )

        binary_size = binary.stat().st_size
        lib_total = sum(
            os.path.getsize(os.path.realpath(p)) for p in libraries.values()
        )
        print(
            f"[{variant}] {binary} "
            f"({binary_size / 1024 / 1024:.1f} MiB), "
            f"{len(libraries)} libraries ({lib_total / 1024 / 1024:.1f} MiB)"
        )

        archive_name = f"{ext_id}-{version}-{variant}.zip"
        archive = pathlib.Path(args.out) / archive_name

        with tempfile.TemporaryDirectory(prefix="sam3d_extension_") as staging:
            staged = pathlib.Path(staging) / PACKAGE.name
            stage_package(
                staged,
                binary,
                libraries,
                variant,
                include_models=args.include_models,
                release=args.release,
            )
            # The conda GCC driver appends $CONDA_PREFIX/lib to the RPATH of
            # every link, so normalise the staged copy to exactly $ORIGIN and
            # remove the checkout path from third-party .rodata strings.
            set_elf_rpath(staged / "bin" / "sam3d-cli")
            if args.release:
                changed = scrub_local_paths(staged)
                if changed:
                    print(
                        f"[{variant}] scrubbed local build paths from "
                        f"{len(changed)} file(s)"
                    )
                assert_no_local_paths(staged)
            verify_staged(staged / "bin")

            if args.no_blender_build:
                build_zip_plain(staged, archive)
            elif not build_zip_blender(staged, archive):
                print(
                    "WARNING: blender not on PATH; built the zip with "
                    "zipfile instead (no manifest validation).",
                    file=sys.stderr,
                )
                build_zip_plain(staged, archive)

        if not args.no_blender_build:
            validate_zip(archive)

        size = archive.stat().st_size / 1024 / 1024
        print(f"Wrote {archive} ({size:.1f} MiB, variant={variant})")
        built.append(archive)

    if not built:
        raise SystemExit("No package was built.")
    print("Install it in Blender with Edit > Preferences > Add-ons > Install from Disk")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", default=str(ROOT / "dist"))
    parser.add_argument(
        "--variant",
        choices=("cpu", "cuda", "both"),
        default="both",
        help="which engine build to bundle (default: both, CUDA skipped if unbuilt)",
    )
    parser.add_argument(
        "--binary",
        default="",
        help="explicit sam3d-cli path (single variant only)",
    )
    parser.add_argument(
        "--cuda-lib-dir",
        default="",
        help="directory holding the CUDA runtime libraries",
    )
    parser.add_argument(
        "--with-cuda-runtime",
        action="store_true",
        help="also bundle the optional CUDA libraries (cuFFT, cuSPARSE, ...)",
    )
    parser.add_argument(
        "--include-models",
        action="store_true",
        help="bundle models/ into the zip (adds ~1.8 GB; off by default)",
    )
    parser.add_argument(
        "--no-blender-build",
        action="store_true",
        help="skip blender --command extension build and use plain zipfile",
    )
    parser.add_argument(
        "--release",
        action="store_true",
        help="omit local repo_root from sam3d_blender.json",
    )
    args = parser.parse_args()

    if args.binary and args.variant == "both":
        parser.error("--binary requires a single --variant")
    return package(args)


if __name__ == "__main__":
    sys.exit(main())
