"""Image previews for the sidebar panel.

The previews are Blender *custom* preview icons: a small RGBA buffer that
Blender draws as an icon.  Four of them are used:

* the **reference** preview shows the image the artist picked,
* the **estimation** preview shows the same image with the 2D skeleton, the
  joint dots, the projected spine and the person box drawn on top, coloured
  by the confidence the engine derived for every joint,
* the **face estimation** preview shows the image with the face box and the
  478 face landmarks of the MediaPipe pipeline drawn on top.

Blender draws a custom preview centred in the square button of the icon
view, so the images are padded into a square canvas first.  The padding is
fully transparent: the preview never paints an opaque border around the
photograph.

Every preview lives in its own ``bpy.utils.previews`` collection so that
Blender can release them again when the extension is unregistered.
"""

from __future__ import annotations

import math
import os

import bpy
import bpy.utils.previews

try:  # Blender ships numpy; the preview drawing needs it.
    import numpy as np

    _HAS_NUMPY = True
except ImportError:  # pragma: no cover - numpy is always there in Blender
    np = None
    _HAS_NUMPY = False


# The preview icons are drawn big, so a few hundred pixels are plenty.
PREVIEW_MAX_SIZE = 1024

# A joint is "sure" above CONFIDENCE_HIGH and "dubious" below CONFIDENCE_MEDIUM.
CONFIDENCE_HIGH = 0.6
CONFIDENCE_MEDIUM = 0.3

COLOR_HIGH = (0.10, 0.90, 0.20, 1.0)
COLOR_MEDIUM = (1.00, 0.80, 0.05, 1.0)
COLOR_LOW = (1.00, 0.12, 0.08, 1.0)
COLOR_BOX = (1.00, 1.00, 1.00, 0.85)

COLOR_FACE = (1.00, 0.45, 0.85, 1.0)

LEGEND = (
    ("high", COLOR_HIGH, "High confidence"),
    ("medium", COLOR_MEDIUM, "Medium confidence"),
    ("low", COLOR_LOW, "Low confidence"),
)

# The joints of the MHR spine, from the pelvis up: the root, the four spine
# joints, the neck and the head.  The indices are the ones the engine uses
# for its own retargeting.
MHR_SPINE_JOINTS = (1, 34, 35, 36, 37, 110, 113)

# The landmark rings of the face that are drawn on the face preview.  The
# MediaPipe face mesh has 478 points; the rings below are the outline of the
# face, the two eyes, the two eyebrows and the two lips.  The indices are
# the ones of the MediaPipe topology - they are not contiguous, so the rings
# are listed one by one.
FACE_OVAL = (
    10, 338, 297, 332, 284, 251, 389, 356, 454, 323, 361, 288, 397, 365,
    379, 378, 400, 377, 152, 148, 176, 149, 150, 136, 172, 58, 132, 93, 234,
    127, 162, 21, 54, 103, 67, 109,
)
FACE_RIGHT_EYE = (
    33, 7, 163, 144, 145, 153, 154, 155, 133, 173, 157, 158, 159, 160, 161,
    246,
)
FACE_LEFT_EYE = (
    263, 249, 390, 373, 374, 380, 381, 382, 362, 398, 384, 385, 386, 387,
    388, 466,
)
FACE_RIGHT_EYEBROW = (70, 63, 105, 66, 107)
FACE_LEFT_EYEBROW = (300, 293, 334, 296, 336)
FACE_LIPS_OUTER = (
    61, 146, 91, 181, 84, 17, 314, 405, 321, 375, 291, 409, 270, 269, 267,
    0, 37, 39, 40, 185,
)
FACE_LIPS_INNER = (
    78, 95, 88, 178, 87, 14, 317, 402, 318, 324, 308, 415, 310, 311, 312,
    13, 82, 81, 80, 191,
)

# The rings that are drawn on the face preview: the indices and whether the
# ring is closed.
FACE_LANDMARK_RINGS = (
    (FACE_OVAL, True),
    (FACE_RIGHT_EYE, True),
    (FACE_LEFT_EYE, True),
    (FACE_RIGHT_EYEBROW, False),
    (FACE_LEFT_EYEBROW, False),
    (FACE_LIPS_OUTER, True),
    (FACE_LIPS_INNER, True),
)

_COLLECTIONS: dict = {}
_PREVIEW_IDS = {
    "reference": "sam3d_reference_preview",
    "estimation": "sam3d_estimation_preview",
    "face": "sam3d_face_preview",
}

# What the previews currently show: (path, modification time, overlay flag).
_STATE = {"reference": None, "estimation": None, "face": None}


def _file_stamp(path: str):
    """The modification time of a file; 0 when it cannot be read."""
    if not path:
        return 0.0
    try:
        return os.path.getmtime(path)
    except OSError:
        return 0.0


# -- registration ---------------------------------------------------------


def register() -> None:
    """Creates the preview collections and the properties that show them."""
    if _COLLECTIONS:
        return

    _COLLECTIONS["reference"] = bpy.utils.previews.new()
    _COLLECTIONS["estimation"] = bpy.utils.previews.new()
    _COLLECTIONS["face"] = bpy.utils.previews.new()
    _COLLECTIONS["legend"] = bpy.utils.previews.new()

    bpy.types.WindowManager.sam3d_reference_preview = bpy.props.EnumProperty(
        items=_reference_items,
    )
    bpy.types.WindowManager.sam3d_estimation_preview = bpy.props.EnumProperty(
        items=_estimation_items,
    )
    bpy.types.WindowManager.sam3d_face_preview = bpy.props.EnumProperty(
        items=_face_items,
    )

    _make_legend()


def unregister() -> None:
    """Releases every preview; Blender frees the icons with the collection."""
    for name in _PREVIEW_IDS.values():
        if hasattr(bpy.types.WindowManager, name):
            try:
                delattr(bpy.types.WindowManager, name)
            except (AttributeError, TypeError):  # pragma: no cover - defensive
                pass

    for collection in _COLLECTIONS.values():
        try:
            bpy.utils.previews.remove(collection)
        except Exception:  # noqa: BLE001 - never block the unregister
            pass
    _COLLECTIONS.clear()
    _STATE["reference"] = None
    _STATE["estimation"] = None
    _STATE["face"] = None


# -- the images -----------------------------------------------------------


def _read_pixels(path: str, max_size: int = PREVIEW_MAX_SIZE):
    """Reads an image into a float RGBA array.

    Returns ``(pixels, width, height, scale_x, scale_y, source_width,
    source_height)`` where the pixels are the (possibly downscaled) image and
    the scales map the original image coordinates onto the preview.  The size
    of the original image is returned as well: the engine reports its 2D
    keypoints in the coordinates of the original file.
    """
    image = bpy.data.images.load(path, check_existing=False)
    try:
        width, height = image.size
        if width < 1 or height < 1:
            raise ValueError("the image has no pixels")
        source_width, source_height = width, height
        scale_x = scale_y = 1.0
        if max(width, height) > max_size:
            factor = max_size / float(max(width, height))
            new_width = max(1, int(round(width * factor)))
            new_height = max(1, int(round(height * factor)))
            image.scale(new_width, new_height)
            scale_x = new_width / float(width)
            scale_y = new_height / float(height)
            width, height = new_width, new_height

        buffer = np.empty(width * height * 4, dtype=np.float32)
        image.pixels.foreach_get(buffer)
        np.clip(buffer, 0.0, 1.0, out=buffer)
        return (
            buffer.reshape(height, width, 4),
            width,
            height,
            scale_x,
            scale_y,
            source_width,
            source_height,
        )
    finally:
        try:
            bpy.data.images.remove(image)
        except (ReferenceError, RuntimeError):  # pragma: no cover - defensive
            pass


def _pad_transparent(pixels, width: int, height: int):
    """Centres the image in a square canvas with transparent padding.

    Blender draws a custom preview centred in the square button of the icon
    view, so a square canvas fills the whole button.  The padding is fully
    transparent - ``(0, 0, 0, 0)`` - so the preview never paints an opaque
    frame around the photograph.
    """
    size = max(width, height)
    canvas = np.zeros((size, size, 4), dtype=np.float32)
    offset_x = (size - width) // 2
    offset_y = (size - height) // 2
    canvas[offset_y : offset_y + height, offset_x : offset_x + width] = pixels
    return canvas


def _set_slot(collection_name: str, slot_name: str, pixels) -> int:
    """Writes an RGBA array into a custom preview slot."""
    collection = _COLLECTIONS.get(collection_name)
    if collection is None or pixels is None:
        return 0

    height, width = pixels.shape[:2]
    slot = collection.get(slot_name)
    if slot is None:
        slot = collection.new(slot_name)

    try:
        slot.is_image_custom = True
        slot.image_size = (width, height)
        _write_pixels(slot, pixels)
    except (TypeError, ValueError, AttributeError):
        # The buffer size changed and the array refused to resize: start over
        # with a fresh slot.
        try:
            del collection[slot_name]
        except KeyError:  # pragma: no cover - defensive
            pass
        slot = collection.new(slot_name)
        slot.is_image_custom = True
        slot.image_size = (width, height)
        _write_pixels(slot, pixels)

    return int(slot.icon_id)


def _write_pixels(slot, pixels) -> None:
    """Copies an RGBA array into the pixel buffer of a preview slot.

    ``foreach_set`` is a hundred times faster than the slice assignment for
    the megapixel buffers of a preview, but it is not available in every
    Blender version, so the slow path is kept as a fallback.
    """
    flat = pixels.reshape(-1)
    try:
        slot.image_pixels_float.foreach_set(flat)
        return
    except (AttributeError, TypeError):  # pragma: no cover - old Blender
        pass
    slot.image_pixels_float[:] = flat.tolist()


def slot_pixels(collection_name: str, slot_name: str):
    """The pixels of a preview slot, or None when there is no such slot.

    The buffer is the one Blender draws, so a test can check what the
    artist really sees.
    """
    collection = _COLLECTIONS.get(collection_name)
    if collection is None:
        return None
    slot = collection.get(slot_name)
    if slot is None:
        return None

    width, height = slot.image_size
    if width < 1 or height < 1:
        return None

    buffer = np.zeros(width * height * 4, dtype=np.float32)
    slot.image_pixels_float.foreach_get(buffer)
    return buffer.reshape(height, width, 4)


def _make_legend() -> None:
    """Creates the three colour swatches of the confidence legend."""
    if not _HAS_NUMPY:
        return
    collection = _COLLECTIONS.get("legend")
    if collection is None:
        return
    for name, color, _description in LEGEND:
        pixels = np.zeros((8, 8, 4), dtype=np.float32)
        pixels[:, :, :] = color
        _set_slot("legend", name, pixels)


# -- the overlay ----------------------------------------------------------


def _confidence_color(value: float):
    if value >= CONFIDENCE_HIGH:
        return COLOR_HIGH
    if value >= CONFIDENCE_MEDIUM:
        return COLOR_MEDIUM
    return COLOR_LOW


def _stamp(pixels, cx: float, cy: float, radius: float, color) -> None:
    """Paints a filled disc."""
    height, width = pixels.shape[:2]
    x0 = max(0, int(math.floor(cx - radius)))
    x1 = min(width - 1, int(math.ceil(cx + radius)))
    y0 = max(0, int(math.floor(cy - radius)))
    y1 = min(height - 1, int(math.ceil(cy + radius)))
    if x1 < x0 or y1 < y0:
        return

    grid_y, grid_x = np.ogrid[y0 : y1 + 1, x0 : x1 + 1]
    mask = ((grid_y - cy) ** 2 + (grid_x - cx) ** 2) <= radius * radius
    region = pixels[y0 : y1 + 1, x0 : x1 + 1]
    region[mask] = color


def _draw_line(pixels, start, end, radius: float, color) -> None:
    """Paints a line by stamping discs along it."""
    x0, y0 = start
    x1, y1 = end
    length = math.hypot(x1 - x0, y1 - y0)
    steps = max(1, int(length / max(1.0, radius * 0.7)))
    for step in range(steps + 1):
        t = step / steps
        _stamp(pixels, x0 + (x1 - x0) * t, y0 + (y1 - y0) * t, radius, color)


def _draw_rect(pixels, x1, y1, x2, y2, radius: float, color) -> None:
    """Paints the outline of a rectangle."""
    corners = ((x1, y1), (x2, y1), (x2, y2), (x1, y2))
    for index in range(4):
        start = corners[index]
        end = corners[(index + 1) % 4]
        _draw_line(pixels, start, end, radius, color)


def _draw_polyline(pixels, points, radius: float, color) -> None:
    """Paints a closed or open polyline."""
    for index in range(len(points) - 1):
        _draw_line(pixels, points[index], points[index + 1], radius, color)


def _overlay_data(output: dict):
    """The pieces of the raw engine output the overlay needs."""
    keypoints: list = []
    confidence: list = []
    pairs: list = []
    bbox: list = []

    projected = output.get("pred_keypoints_2d") or []
    if projected:
        keypoints = projected[0] or []

    scores = output.get("keypoint_confidence") or []
    if scores:
        confidence = scores[0] or []

    pairs = output.get("skeleton_pairs") or []

    detections = output.get("detections") or []
    if detections:
        bbox = detections[0].get("bbox_xyxy") or []

    return keypoints, confidence, pairs, bbox


def _project_mhr_joints(output: dict, image_width: int, image_height: int):
    """The 2D positions of the MHR spine joints, in image pixels.

    The 2D keypoints of the engine do not cover the spine, so the preview
    projects the joints of the model itself.  The projection is the one the
    engine uses for its own keypoints: the joint is moved by the camera
    translation, divided by its depth and projected with the focal length.
    """
    joints = output.get("pred_joint_coords") or []
    if not joints:
        return []
    coords = joints[0]
    if not coords:
        return []

    focal = (output.get("focal_length") or [0.0])[0]
    translation = (output.get("pred_cam_t") or [[0.0, 0.0, 0.0]])[0]
    if not focal or not translation or len(translation) < 3:
        return []

    points: list = []
    for index in MHR_SPINE_JOINTS:
        if index >= len(coords):
            break
        point = coords[index]
        if len(point) < 3:
            continue
        x = point[0] + translation[0]
        y = point[1] + translation[1]
        z = point[2] + translation[2]
        if z <= 0.05:
            continue
        u = focal * (x / z) + image_width * 0.5
        v = focal * (y / z) + image_height * 0.5
        points.append((u, v))

    return points


def _point_confidence(x: float, y: float, image_width: int, image_height: int, bbox: list, det_score: float) -> float:
    if not math.isfinite(x) or not math.isfinite(y):
        return 0.0
    max_x, max_y = float(max(1, image_width - 1)), float(max(1, image_height - 1))
    img_m = max(8.0, 0.05 * float(min(image_width, image_height)))
    img_o = math.hypot(max(-x, x - max_x, 0.0), max(-y, y - max_y, 0.0))
    if img_o >= img_m:
        return 0.0
    conf = max(0.0, min(1.0, det_score)) * (1.0 - img_o / img_m)
    if len(bbox) == 4:
        bx1, by1, bx2, by2 = (float(v) for v in bbox)
        bx1, bx2, by1, by2 = min(bx1, bx2), max(bx1, bx2), min(by1, by2), max(by1, by2)
        box_m = max(8.0, 0.30 * math.hypot(bx2 - bx1, by2 - by1))
        box_o = math.hypot(max(bx1 - x, x - bx2, 0.0), max(by1 - y, y - by2, 0.0))
        if box_o >= box_m:
            return 0.0
        conf *= 1.0 - box_o / box_m
    return max(0.0, min(1.0, conf))


def _draw_overlay(pixels, width: int, height: int, scale_x: float, scale_y: float,
                  output: dict) -> None:
    """Draws the skeleton, the joints and the person box onto the image."""
    keypoints, confidence, pairs, bbox = _overlay_data(output)
    if not keypoints and len(bbox) != 4:
        return

    radius = max(1.0, min(width, height) / 160.0)

    def to_pixels(x: float, y: float):
        # The engine counts rows from the top, Blender from the bottom.
        return (x * scale_x, height - 1.0 - y * scale_y)

    if len(bbox) == 4:
        x1, y1, x2, y2 = (float(value) for value in bbox)
        top_left = to_pixels(min(x1, x2), min(y1, y2))
        bottom_right = to_pixels(max(x1, x2), max(y1, y2))
        _draw_rect(
            pixels,
            top_left[0],
            top_left[1],
            bottom_right[0],
            bottom_right[1],
            max(1.0, radius * 0.6),
            COLOR_BOX,
        )

    if not keypoints:
        return

    for pair in pairs:
        if len(pair) < 2:
            continue
        first = int(pair[0])
        second = int(pair[1])
        if first >= len(keypoints) or second >= len(keypoints):
            continue
        start_point = keypoints[first]
        end_point = keypoints[second]
        if len(start_point) < 2 or len(end_point) < 2:
            continue

        # A limb is only as certain as its weaker end.
        values = []
        for index in (first, second):
            if index < len(confidence):
                values.append(float(confidence[index]))
        value = min(values) if values else 1.0
        color = _confidence_color(value)

        start = to_pixels(float(start_point[0]), float(start_point[1]))
        end = to_pixels(float(end_point[0]), float(end_point[1]))
        _draw_line(pixels, start, end, radius, color)

    for index, point in enumerate(keypoints):
        if len(point) < 2:
            continue
        value = float(confidence[index]) if index < len(confidence) else 1.0
        color = _confidence_color(value)
        center = to_pixels(float(point[0]), float(point[1]))
        _stamp(pixels, center[0], center[1], radius * 1.15, color)


def _draw_spine(pixels, width: int, height: int, scale_x: float, scale_y: float, output: dict, source_width: int, source_height: int) -> None:
    points = _project_mhr_joints(output, source_width, source_height)
    if len(points) < 2:
        return
    dets = output.get("detections") or []
    bbox = (dets[0].get("bbox_xyxy") or []) if dets else []
    det_score = float(dets[0].get("score", 1.0)) if dets else 1.0
    radius = max(1.0, min(width, height) / 160.0)
    conf = [_point_confidence(x, y, source_width, source_height, bbox, det_score) for x, y in points]
    pts = [(x * scale_x, height - 1.0 - y * scale_y) for x, y in points]
    for i in range(len(pts) - 1):
        _draw_line(pixels, pts[i], pts[i + 1], radius, _confidence_color(min(conf[i], conf[i + 1])))
    for i, pt in enumerate(pts):
        _stamp(pixels, pt[0], pt[1], radius * 1.15, _confidence_color(conf[i]))

def _face_box(face: dict, source_width: int, source_height: int):
    """The face box in image pixels, or None when there is none.

    The engine reports the box of the detector in normalized coordinates
    (0..1) while the landmarks are in pixels, so the box is scaled here.
    A box that is already in pixels is used as it is.
    """
    box = face.get("bbox") or []
    if len(box) != 4:
        return None

    x, y, box_width, box_height = (float(value) for value in box)
    if max(x, y, box_width, box_height) <= 1.0:
        x *= source_width
        y *= source_height
        box_width *= source_width
        box_height *= source_height
    return x, y, box_width, box_height


def _draw_face_overlay(pixels, width: int, height: int, scale_x: float,
                       scale_y: float, face: dict, source_width: int,
                       source_height: int) -> None:
    """Draws the face box and the face landmarks onto the image."""
    if not face:
        return

    radius = max(1.0, min(width, height) / 220.0)

    def to_pixels(x: float, y: float):
        return (x * scale_x, height - 1.0 - y * scale_y)

    box = _face_box(face, source_width, source_height)
    if box is not None:
        x, y, box_width, box_height = box
        top_left = to_pixels(x, y)
        bottom_right = to_pixels(x + box_width, y + box_height)
        _draw_rect(
            pixels,
            top_left[0],
            top_left[1],
            bottom_right[0],
            bottom_right[1],
            max(1.0, radius * 0.6),
            COLOR_FACE,
        )

    landmarks = face.get("landmarks") or []
    for ring, closed in FACE_LANDMARK_RINGS:
        if not ring or max(ring) >= len(landmarks):
            continue
        points = []
        for index in ring:
            point = landmarks[index]
            if len(point) < 2:
                continue
            points.append(to_pixels(float(point[0]), float(point[1])))
        if len(points) < 2:
            continue
        if closed:
            points.append(points[0])
        _draw_polyline(pixels, points, radius * 0.55, COLOR_FACE)
        for point in points:
            _stamp(pixels, point[0], point[1], radius * 0.8, COLOR_FACE)


# -- the public API -------------------------------------------------------


def set_reference(path: str) -> None:
    """Shows the reference image in the reference preview."""
    if not _COLLECTIONS or not _HAS_NUMPY:
        return
    path = path or ""
    if not path or not os.path.isfile(path):
        clear_reference()
        return
    try:
        pixels, width, height, _sx, _sy, _sw, _sh = _read_pixels(path)
    except (RuntimeError, ValueError, OSError):
        clear_reference()
        return
    _set_slot("reference", "reference", _pad_transparent(pixels, width, height))
    _STATE["reference"] = (path, _file_stamp(path))


def clear_reference() -> None:
    """Removes the reference preview."""
    collection = _COLLECTIONS.get("reference")
    if collection is None:
        return
    try:
        del collection["reference"]
    except KeyError:
        pass
    _STATE["reference"] = None


def set_estimation(estimation, show_overlay: bool = True) -> None:
    """Shows the estimation preview: the image with the skeleton on top."""
    if not _COLLECTIONS or not _HAS_NUMPY:
        return
    if estimation is None:
        clear_estimation()
        return

    path = getattr(estimation, "image_path", "") or ""
    if not path or not os.path.isfile(path):
        clear_estimation()
        return

    try:
        pixels, width, height, scale_x, scale_y, source_w, source_h = _read_pixels(path)
    except (RuntimeError, ValueError, OSError):
        clear_estimation()
        return

    if show_overlay:
        output = getattr(estimation, "output", {}) or {}
        _draw_overlay(pixels, width, height, scale_x, scale_y, output)
        _draw_spine(
            pixels, width, height, scale_x, scale_y, output, source_w, source_h
        )

    _set_slot("estimation", "estimation", _pad_transparent(pixels, width, height))
    _STATE["estimation"] = (path, _file_stamp(path), bool(show_overlay))


def clear_estimation() -> None:
    """Removes the estimation preview."""
    collection = _COLLECTIONS.get("estimation")
    if collection is None:
        return
    try:
        del collection["estimation"]
    except KeyError:
        pass
    _STATE["estimation"] = None


def set_face(face_cache, show_overlay: bool = True) -> None:
    """Shows the face estimation preview: the image with the face on top."""
    if not _COLLECTIONS or not _HAS_NUMPY:
        return
    if face_cache is None:
        clear_face()
        return

    path = getattr(face_cache, "image_path", "") or ""
    if not path or not os.path.isfile(path):
        clear_face()
        return

    try:
        pixels, width, height, scale_x, scale_y, source_w, source_h = _read_pixels(path)
    except (RuntimeError, ValueError, OSError):
        clear_face()
        return

    if show_overlay:
        face = getattr(face_cache, "face", None) or {}
        _draw_face_overlay(
            pixels, width, height, scale_x, scale_y, face, source_w, source_h
        )

    _set_slot("face", "face", _pad_transparent(pixels, width, height))
    _STATE["face"] = (path, _file_stamp(path), bool(show_overlay))


def clear_face() -> None:
    """Removes the face estimation preview."""
    collection = _COLLECTIONS.get("face")
    if collection is None:
        return
    try:
        del collection["face"]
    except KeyError:
        pass
    _STATE["face"] = None


def reference_icon_id() -> int:
    """The icon id of the reference preview (0 when there is none)."""
    collection = _COLLECTIONS.get("reference")
    if collection is None:
        return 0
    slot = collection.get("reference")
    return int(slot.icon_id) if slot is not None else 0


def estimation_icon_id() -> int:
    """The icon id of the estimation preview (0 when there is none)."""
    collection = _COLLECTIONS.get("estimation")
    if collection is None:
        return 0
    slot = collection.get("estimation")
    return int(slot.icon_id) if slot is not None else 0


def face_icon_id() -> int:
    """The icon id of the face estimation preview (0 when there is none)."""
    collection = _COLLECTIONS.get("face")
    if collection is None:
        return 0
    slot = collection.get("face")
    return int(slot.icon_id) if slot is not None else 0


def legend_icon_id(level: str) -> int:
    """The icon id of one confidence legend swatch."""
    collection = _COLLECTIONS.get("legend")
    if collection is None:
        return 0
    slot = collection.get(level)
    return int(slot.icon_id) if slot is not None else 0


def _reference_items(self, context):
    icon = reference_icon_id()
    if not icon:
        return []
    return [("reference", "Reference", "Reference image preview", icon, 0)]


def _estimation_items(self, context):
    icon = estimation_icon_id()
    if not icon:
        return []
    return [("estimation", "Estimation", "Estimation preview", icon, 0)]


def _face_items(self, context):
    icon = face_icon_id()
    if not icon:
        return []
    return [("face", "Face", "Face estimation preview", icon, 0)]


def ensure_reference(context) -> None:
    """Keeps the reference preview in sync with the scene.

    The preview follows the picked image and reloads itself when the file
    changed on disk.
    """
    settings = getattr(context.scene, "sam3d_pose", None)
    if settings is None:
        return
    path = bpy.path.abspath(settings.image_path or "")
    if (path, _file_stamp(path)) != _STATE["reference"]:
        set_reference(path)


def ensure_estimation(context) -> None:
    """Keeps the estimation preview in sync with the cached estimation."""
    from . import estimation as estimation_module

    cache = estimation_module.get()
    if cache is None:
        if _STATE["estimation"] is not None:
            clear_estimation()
        return

    settings = getattr(context.scene, "sam3d_pose", None)
    overlay = bool(getattr(settings, "show_overlay", True))
    path = getattr(cache, "image_path", "") or ""
    if (path, _file_stamp(path), overlay) != _STATE["estimation"]:
        set_estimation(cache, overlay)


def ensure_face(context) -> None:
    """Keeps the face estimation preview in sync with the cached result."""
    from . import estimation as estimation_module

    cache = estimation_module.get_face()
    if cache is None:
        if _STATE["face"] is not None:
            clear_face()
        return

    settings = getattr(context.scene, "sam3d_pose", None)
    overlay = bool(getattr(settings, "show_face_overlay", True))
    path = getattr(cache, "image_path", "") or ""
    if (path, _file_stamp(path), overlay) != _STATE["face"]:
        set_face(cache, overlay)


def draw_reference(layout, context, scale: float = 4.0) -> None:
    """Draws the reference preview widget."""
    ensure_reference(context)
    if not reference_icon_id():
        layout.label(text="No reference image yet", icon="INFO")
        return
    layout.template_icon_view(
        context.window_manager,
        _PREVIEW_IDS["reference"],
        show_labels=False,
        scale=scale,
        scale_popup=max(scale, 6.0),
    )


def draw_estimation(layout, context, scale: float = 5.0) -> None:
    """Draws the estimation preview widget."""
    ensure_estimation(context)
    if not estimation_icon_id():
        layout.label(text="No estimation yet", icon="INFO")
        return
    layout.template_icon_view(
        context.window_manager,
        _PREVIEW_IDS["estimation"],
        show_labels=False,
        scale=scale,
        scale_popup=max(scale, 6.0),
    )


def draw_face(layout, context, scale: float = 5.0) -> None:
    """Draws the face estimation preview widget."""
    ensure_face(context)
    if not face_icon_id():
        layout.label(text="No face estimation yet", icon="INFO")
        return
    layout.template_icon_view(
        context.window_manager,
        _PREVIEW_IDS["face"],
        show_labels=False,
        scale=scale,
        scale_popup=max(scale, 6.0),
    )


def draw_legend(layout) -> None:
    """Draws the colour legend of the confidence coding."""
    row = layout.row(align=True)
    row.alignment = "CENTER"
    for index, (name, _color, description) in enumerate(LEGEND):
        if index > 0:
            row.separator(factor=2.0)
        icon = legend_icon_id(name)
        if icon:
            row.label(text=description.split(" ")[0], icon_value=icon)
        else:
            row.label(text=description)
