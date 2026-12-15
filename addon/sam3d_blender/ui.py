"""The layout constants and helpers that the sidebar and preferences share."""

from __future__ import annotations

import textwrap

BUTTON_SCALE_Y = 1.5
INPUT_SCALE_Y = 1.3
DEFAULT_WRAP_WIDTH = 44

RESULT_STATUS_ICONS = {
    "READY": "CHECKMARK",
    "APPLIED": "CHECKMARK",
    "PASSED": "CHECKMARK",
    "SUCCESS": "CHECKMARK",
    "INFO": "INFO",
    "SKIPPED": "INFO",
    "INSPECT": "INFO",
    "RUNNING": "TIME",
    "CANCELLED": "CANCEL",
    "FAILED": "ERROR",
    "ERROR": "ERROR",
}

RESULT_STATUS_LABELS = {
    "READY": "Ready",
    "APPLIED": "Applied",
    "PASSED": "Success",
    "SUCCESS": "Success",
    "INFO": "Info",
    "SKIPPED": "Skipped",
    "INSPECT": "Inspect",
    "RUNNING": "Running",
    "CANCELLED": "Cancelled",
    "FAILED": "Failed",
    "ERROR": "Error",
}


def draw_collapsible_box(
    layout,
    data,
    prop_name: str,
    title: str,
    count: int | None = None,
):
    """Draw a box whose header toggles a boolean on a property group or settings."""
    box = layout.box()
    box.use_property_split = False
    expanded = getattr(data, prop_name)
    box.prop(
        data,
        prop_name,
        text=title if count is None else f"{title} ({count})",
        icon="TRIA_DOWN" if expanded else "TRIA_RIGHT",
        emboss=False,
    )
    return box, expanded


def draw_action_button(
    layout,
    idname: str,
    text: str,
    *,
    icon: str = "NONE",
    **properties,
):
    """Draw one tall operator button and set the given operator properties."""
    col = layout.column()
    col.scale_y = BUTTON_SCALE_Y
    button = col.operator(idname, text=text, icon=icon)

    for name, value in properties.items():
        setattr(button, name, value)

    return button


def draw_value_row(layout, label: str, value):
    """Draw a label on the left and a right-aligned value."""
    row = layout.row(align=True)
    row.label(text=label)

    value_row = row.row(align=True)
    value_row.alignment = "RIGHT"
    value_row.label(text=str(value))

    return row


def draw_model_row(
    layout,
    label: str,
    target: str,
    *,
    loaded: bool,
    running: bool,
    busy: bool,
    factor: float = 0.19,
    status_factor: float = 0.55,
    show_status: bool = True,
) -> None:
    """One resident-model row: name, an optional state, and its Load/Unload button.

    ``factor`` is the width of the label column: pass the ratio the surrounding
    box uses for its other label/value rows so every row lines up (the
    preferences use 0.19, like ``Worker:`` and ``Body models:``).  With
    ``show_status`` the value column is split again so the state label and the
    button share it, which keeps the button compact and leaves a clear gap
    between the two instead of jamming them together.  Without it the state is
    omitted and the button fills the value column, for a row whose state is
    already shown elsewhere.  The button is drawn at ``BUTTON_SCALE_Y``, the
    same height as every other action button.
    """
    split = layout.split(factor=factor, align=True)
    split.scale_y = BUTTON_SCALE_Y
    split.label(text=label)

    value = split.row(align=True)
    if show_status:
        columns = value.split(factor=status_factor, align=True)
        columns.label(text="Loaded" if loaded else "Unloaded")
        button = columns.row(align=True)
    else:
        button = value.row(align=True)

    if loaded:
        button.enabled = running and not busy
        op = button.operator("sam3d.unload_worker", text="Unload", icon="CANCEL")
        op.target = target
    else:
        button.enabled = not busy
        op = button.operator("sam3d.worker_start", text="Load", icon="PLAY")
        op.target = target


def draw_worker_toggle(
    layout, *, body_loaded: bool, face_loaded: bool, running: bool, busy: bool
) -> None:
    """One button that loads both models or frees both, depending on state."""
    both_loaded = body_loaded and face_loaded
    row = layout.row()
    row.scale_y = BUTTON_SCALE_Y
    row.enabled = (running and not busy) if both_loaded else (not busy)
    if both_loaded:
        row.operator(
            "sam3d.unload_worker", text="Unload All", icon="CANCEL"
        ).target = "ALL"
    else:
        row.operator(
            "sam3d.worker_start", text="Load All", icon="PLAY"
        ).target = "BOTH"


def draw_result_card(
    layout,
    title: str,
    status: str,
    *,
    icon: str | None = None,
    alert: bool = False,
):
    """Draw a standardized item card for an operation result."""
    item = layout.box()
    item.use_property_split = False
    item.alert = alert or status in {"FAILED", "ERROR"}

    header = item.row(align=True)
    header.label(text=title)

    status_row = header.row(align=True)
    status_row.alignment = "RIGHT"
    display_label = RESULT_STATUS_LABELS.get(status, status.capitalize())
    display_icon = icon if icon is not None else RESULT_STATUS_ICONS.get(status, "NONE")
    if display_icon != "NONE":
        status_row.label(text="", icon=display_icon)
    status_row.label(text=display_label)

    return item


def draw_multiline_message(layout, context, message: str, width_offset: int = 48):
    """Draw wrapped multiline text adjusted to current viewport width."""
    if not message:
        return

    ui_scale = getattr(getattr(context, "preferences", None), "system", None)
    scale = getattr(ui_scale, "ui_scale", 1.0)
    region = getattr(context, "region", None)
    region_width = getattr(region, "width", 300) or 300
    available_width = region_width / scale - width_offset
    characters_per_line = max(10, int(available_width / 7))

    message_column = layout.column(align=True)
    for paragraph in message.splitlines():
        for line in textwrap.wrap(paragraph, width=characters_per_line):
            message_column.label(text=line)


def wrapped_labels(
    layout, text: str, *, icon: str = "NONE", width: int = DEFAULT_WRAP_WIDTH
) -> None:
    """Draws multi-line text in narrow Blender panels without truncating."""
    lines = textwrap.wrap(str(text or ""), width=max(16, int(width))) or [""]
    for index, line in enumerate(lines):
        layout.label(text=line, icon=icon if index == 0 else "NONE")
