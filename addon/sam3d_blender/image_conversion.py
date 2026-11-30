"""Conversion of images the engine cannot decode.

``sam3d-cli`` reads JPEG, PNG, BMP, Targa and Netpbm (the ``STBI_ONLY_*``
build of stb_image).  Blender reads more: WebP, TIFF, OpenEXR and Radiance
HDR.  Instead of rebuilding the engine with more decoders, the extension
converts those files to an 8-bit PNG before the inference.

The conversion is a Blender operation, so it has to run on the main thread:
:meth:`convert_if_needed` is called from the operator, before the worker
thread is started.  The converted file lives in a managed temporary
directory and is removed as soon as the engine is done with it.
"""

from __future__ import annotations

import hashlib
import os
import shutil
import tempfile
import threading

from .image_formats import is_convertible

try:  # Blender is only needed for the conversion itself.
    import bpy
except ImportError:  # pragma: no cover - the module is importable outside Blender
    bpy = None


_LOCK = threading.Lock()
_TEMP_DIR: str | None = None
_IN_USE: dict[str, int] = {}

class ConversionError(RuntimeError):
    pass

def managed_directory() -> str:
    global _TEMP_DIR
    with _LOCK:
        if _TEMP_DIR is None or not os.path.isdir(_TEMP_DIR):
            _TEMP_DIR = tempfile.mkdtemp(prefix="sam3d_convert_")
        return _TEMP_DIR

def _target_path(source: str) -> str:
    """A unique name for the converted copy of `source`.

    The name carries a digest of the source, so the same file converts to
    the same name and a changed file gets a new one.
    """
    try:
        stat = os.stat(source)
        stamp = f"{os.path.abspath(source)}:{stat.st_size}:{stat.st_mtime_ns}"
    except OSError:
        stamp = os.path.abspath(source)

    digest = hashlib.sha1(stamp.encode("utf-8")).hexdigest()[:16]
    stem = os.path.splitext(os.path.basename(source))[0]
    safe = "".join(character if character.isalnum() or character in "-_" else "_"
                   for character in stem)[:48]
    return os.path.join(managed_directory(), f"{safe}_{digest}.png")


def _save_png(image, target: str) -> None:
    """Writes an image datablock as an 8-bit PNG.

    The scene's image settings decide the format, the bit depth and the
    colour mode; they are restored right after the file was written.  The
    "Standard" view transform keeps the conversion faithful - a filmic look
    would change the colours of the reference image.
    """
    scene = getattr(bpy.context, "scene", None)
    if scene is None:
        scenes = list(bpy.data.scenes)
        if not scenes:
            raise ConversionError("the image conversion needs a scene")
        scene = scenes[0]

    image_settings = scene.render.image_settings
    view = scene.view_settings

    old_format = image_settings.file_format
    old_depth = image_settings.color_depth
    old_mode = image_settings.color_mode
    old_transform = view.view_transform
    old_look = view.look

    try:
        image_settings.file_format = "PNG"
        image_settings.color_depth = "8"
        image_settings.color_mode = (
            "RGBA" if getattr(image, "channels", 4) > 3 else "RGB"
        )
        try:
            view.view_transform = "Standard"
            view.look = "None"
        except (AttributeError, TypeError):  # pragma: no cover - exotic OCIO configs
            pass

        image.save_render(target, scene=scene)
    finally:
        image_settings.file_format = old_format
        image_settings.color_depth = old_depth
        image_settings.color_mode = old_mode
        try:
            view.view_transform = old_transform
            view.look = old_look
        except (AttributeError, TypeError):  # pragma: no cover - exotic OCIO configs
            pass


def convert_if_needed(path: str) -> str:
    """Returns a path that sam3d-cli can decode.

    Native formats are returned unchanged; every other format Blender can
    read is converted to an 8-bit PNG in the managed temporary directory.

    This is a Blender operation and must run on the main thread.  The image
    datablock is removed again immediately, so nothing is left behind in the
    .blend file.
    """
    if not path or not is_convertible(path):
        return path

    if bpy is None:  # pragma: no cover - only outside Blender
        raise ConversionError("the image conversion needs Blender")

    target = _target_path(path)
    with _LOCK:
        if os.path.isfile(target):
            # The very same file was converted before and is still there.
            _IN_USE[target] = _IN_USE.get(target, 0) + 1
            return target

    try:
        image = bpy.data.images.load(path, check_existing=False)
    except RuntimeError as exc:
        raise ConversionError(f"Blender cannot read {path}: {exc}") from exc

    try:
        _save_png(image, target)
    except Exception as exc:  # noqa: BLE001 - every failure is reported the same way
        raise ConversionError(f"Cannot convert {path} to PNG: {exc}") from exc
    finally:
        # The datablock must not survive the conversion: it would be saved
        # into the .blend file.
        try:
            bpy.data.images.remove(image)
        except (ReferenceError, RuntimeError):  # pragma: no cover - defensive
            pass

    if not os.path.isfile(target):
        raise ConversionError(f"Blender did not write {target}")

    with _LOCK:
        _IN_USE[target] = _IN_USE.get(target, 0) + 1
    return target


def release(path: str) -> None:
    """Gives a converted file back and removes it when no job still uses it."""
    if not path:
        return

    remove = False
    with _LOCK:
        count = _IN_USE.get(path, 0)
        if count <= 0:
            return
        if count == 1:
            _IN_USE.pop(path, None)
            remove = True
        else:
            _IN_USE[path] = count - 1
    if remove:
        try:
            os.remove(path)
        except OSError:
            pass


def cleanup() -> None:
    """Removes every converted file that no inference is using."""
    with _LOCK:
        directory = _TEMP_DIR
        active = set(_IN_USE.keys())
    if not directory or not os.path.isdir(directory):
        return

    for name in os.listdir(directory):
        path = os.path.join(directory, name)
        if path in active:
            continue
        try:
            if os.path.isdir(path):
                shutil.rmtree(path, ignore_errors=True)
            else:
                os.remove(path)
        except OSError:  # pragma: no cover - defensive
            pass


def remove_managed_directory() -> None:
    """Removes the managed directory itself; used when the extension stops."""
    global _TEMP_DIR

    cleanup()
    with _LOCK:
        directory = _TEMP_DIR
        _TEMP_DIR = None
        _IN_USE.clear()
    if directory and os.path.isdir(directory):
        shutil.rmtree(directory, ignore_errors=True)
