"""The image formats the extension accepts.

The engine builds stb_image with ``STBI_ONLY_JPEG``, ``STBI_ONLY_PNG``,
``STBI_ONLY_BMP``, ``STBI_ONLY_TGA`` and ``STBI_ONLY_PNM``
(``engine/src/inference/image_io.cpp``).  Those are the formats
``sam3d-cli`` decodes natively.

Blender itself reads a few more formats (WebP, TIFF, OpenEXR and Radiance
HDR).  The extension converts those to an 8-bit PNG before it hands the file
to the engine, so the artist may pick any of them - see
``sam3d_blender.image_conversion``.

The native list is the contract with the C++ side: the parity test compares
it against the ``STBI_ONLY_*`` defines of the engine, so it must stay
exactly in sync.
"""

from __future__ import annotations

import os

# The formats stb_image decodes without help (STBI_ONLY_JPEG/PNG/BMP/TGA/PNM).
NATIVE_IMAGE_EXTENSIONS = ("jpg", "jpeg", "png", "bmp", "tga", "ppm", "pgm", "pnm")

# The formats Blender reads but the engine does not: they are converted to
# an 8-bit PNG on the main thread before the inference.
CONVERTIBLE_IMAGE_EXTENSIONS = ("webp", "tif", "tiff", "exr", "hdr")

# Everything the file browser offers.
SUPPORTED_IMAGE_EXTENSIONS = NATIVE_IMAGE_EXTENSIONS + CONVERTIBLE_IMAGE_EXTENSIONS

# Kept for compatibility: the old name of the native list.
IMAGE_EXTENSIONS = NATIVE_IMAGE_EXTENSIONS


def _glob(extensions) -> str:
    """The browser pattern for a list of extensions, in both cases."""
    return ";".join(f"*.{extension};*.{extension.upper()}" for extension in extensions)


# Only the formats the engine decodes - the contract with the C++ side.
NATIVE_IMAGE_FILTER_GLOB = _glob(NATIVE_IMAGE_EXTENSIONS)

# The browser pattern of the image picker: every accepted format.
IMAGE_FILTER_GLOB = _glob(SUPPORTED_IMAGE_EXTENSIONS)


def extension_of(path: str) -> str:
    """The lower case extension of a path, without the dot."""
    return os.path.splitext(path or "")[1].lstrip(".").lower()


def is_native(path: str) -> bool:
    """True when sam3d-cli decodes this file on its own."""
    return extension_of(path) in NATIVE_IMAGE_EXTENSIONS


def is_convertible(path: str) -> bool:
    """True when the file has to be converted before the engine sees it."""
    return extension_of(path) in CONVERTIBLE_IMAGE_EXTENSIONS
