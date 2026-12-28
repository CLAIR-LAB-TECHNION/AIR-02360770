"""Utility code for Tutorial 09 (MCTS for Robots).

- `scene.py` builds the scene, sets which box is empty, and reads the board.
- `skills.py` holds the robot's skill for loading a box, which uses inverse kinematics,
  motion planning with OMPL, and position control.
- `simulator.py` is the fast simulator that the search uses. It has no robot.
- `search.py` is the search itself, a simplified version of POMCP.
- `planning.py` holds the breadth-first search from the task planning tutorial.
- `experiments.py` measures how often the robot succeeds.
- `visualization.py` makes the plots and videos.
"""

from .experiments import measure_success_rate
from .planning import bfs
from .scene import BOXES, SLOTS, build_scene_spec, observe, reset, set_empty_box
from .search import BackgroundSearch, SearchTree, run_mcts
from .simulator import BoardSimulator
from .skills import load_box, start_real_time_clock, wait
from .visualization import (plot_belief_update, plot_state_action_values, plot_success_rates, plot_tilts, plot_timelines,
                            render_snapshots, take_snapshot)
