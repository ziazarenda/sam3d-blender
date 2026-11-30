"""The layout constants that the sidebar and the preferences share.

Blender's default widgets are rather small in the narrow columns of the
sidebar and of the preferences page, so the buttons and the text fields get
a little more room.  Both numbers are multipliers of the default widget
height.
"""

from __future__ import annotations


# The height multiplier of a row that holds buttons.
BUTTON_SCALE_Y = 1.5

# The height multiplier of a row that holds a text field.
INPUT_SCALE_Y = 1.3
