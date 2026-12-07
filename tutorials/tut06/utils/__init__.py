"""Utility code for Tutorial 06 (Robot Perception).

This package holds the scene setup for the notebook and, in `control.py`, the
control policies from Tutorial 03, which the last section runs with the camera
in the loop. The perception code this tutorial teaches (color thresholding and
the projection from pixels to world coordinates) lives in the notebook cells
themselves.
"""

from .scene import build_scene_spec
