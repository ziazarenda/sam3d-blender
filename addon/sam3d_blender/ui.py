"""The layout constants and helpers that the sidebar and preferences share.

Blender's default widgets are rather small in the narrow columns of the
sidebar and of the preferences page, so the buttons and the text fields get
a little more room.  Both numbers are multipliers of the default widget
height.
"""

from __future__ import annotations

import textwrap

# The height multiplier of a row that holds buttons.
BUTTON_SCALE_Y = 1.5

# The height multiplier of a row that holds a text field.
INPUT_SCALE_Y = 1.3

DEFAULT_WRAP_WIDTH = 44


def wrapped_labels(
    layout, text: str, *, icon: str = "NONE", width: int = DEFAULT_WRAP_WIDTH
) -> None:
    """Draws multi-line text in narrow Blender panels without truncating."""
    lines = textwrap.wrap(str(text or ""), width=max(16, int(width))) or [""]
    for index, line in enumerate(lines):
        layout.label(text=line, icon=icon if index == 0 else "NONE")
