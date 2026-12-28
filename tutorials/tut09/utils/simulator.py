"""The planner's simulator for the Tut09 notebook (MCTS for Robots).

It simulates only the board and the boxes. Instead of moving a robot, it puts a box
directly above its slot and lets it go, because that is the only part of the skill
that decides whether the board tips over.
"""

import mujoco
import numpy as np

from .scene import BOXES, EMPTY, FULL, SLOTS, build_scene_spec, observe, set_empty_box, slot_pose


class BoardSimulator:
    """Simulates loading boxes onto the balance board, without the robot.

    Args:
        scene_path (str): Path to the scene's MJCF file.
        seed (int): Seed for everything that is random in the simulator.
        noise (float): Standard deviation of the placement error in meters.
        settle_time (float): How long to simulate after each box at most, in seconds.
        partial_credit (bool): Whether the reward counts the boxes that were loaded before a box fell.
        record (bool): Whether to record a video of the simulation in `frames`, with 25 frames per second.
    """

    def __init__(self, scene_path: str = "scene.mjcf", seed: int = None, noise: float = 0.003, settle_time: float = 2.5,
                 partial_credit: bool = True, record: bool = False):
        spec = build_scene_spec(scene_path)
        spec.option.timestep = 0.004  # larger steps than in the full simulation, to save time
        self.model = spec.compile()
        self.data = mujoco.MjData(self.model)
        self.settle_steps = round(settle_time / self.model.opt.timestep)
        self.noise = noise
        self.partial_credit = partial_credit
        self.rng = np.random.default_rng(seed)
        self.loaded = {}  # box -> slot
        self.renderer = mujoco.Renderer(self.model) if record else None
        self.frames = []

    def reset(self, empty_box: str, loaded: dict[str, int] = {}):
        """Start from a given state.

        Args:
            empty_box (str): The box that is empty in this simulation. The simulator does not know if this is true.
            loaded (dict[str, int]): The slots of the boxes that are already on the board.
        """
        set_empty_box(self.model, empty_box)
        mujoco.mj_resetData(self.model, self.data)
        self.loaded = {}
        self.frames = []

        if loaded:
            # tilt the board to where the weights balance the spring, and put the boxes on it
            joint = self.model.joint("board_hinge")
            for _ in range(20):
                mujoco.mj_forward(self.model, self.data)
                torque = 0
                for box, slot in loaded.items():
                    lever = slot_pose(self.data, slot)[0][1] - self.data.body("board").xpos[1]
                    torque += 9.81 * (EMPTY if box == empty_box else FULL) * lever
                self.data.joint("board_hinge").qpos = -torque / joint.stiffness[0]
            mujoco.mj_forward(self.model, self.data)
            for box, slot in loaded.items():
                self._put(box, *slot_pose(self.data, slot))
            mujoco.mj_forward(self.model, self.data)  # update the positions of the boxes
            self.loaded = dict(loaded)

    def actions(self) -> list[tuple[str, int]]:
        """List the applicable actions. Each action loads one box onto one free slot."""
        if self.is_done():
            return []
        return [(box, slot) for box in BOXES if box not in self.loaded
                for slot in SLOTS if slot not in self.loaded.values()]

    def random_action(self) -> tuple[str, int]:
        """Choose one of the applicable actions uniformly at random."""
        actions = self.actions()
        return actions[self.rng.integers(len(actions))]

    def step(self, action: tuple[str, int]) -> tuple[int, bool]:
        """
        Load a box, and wait until the board stops moving.

        Args:
            action (tuple[str, int]): The box to load, and the slot to place it on.

        Returns:
            tuple[int, bool]: The tilt of the board, and whether the load is stable (see `observe`).
        """
        box, slot = action
        mujoco.mj_forward(self.model, self.data)
        position, rotation = slot_pose(self.data, slot, height=0.004)
        position[:2] += self.noise * self.rng.standard_normal(2)
        self._put(box, position, rotation)
        self.loaded[box] = slot
        self._settle()
        return observe(self.data, self.loaded)

    def is_stable(self) -> bool:
        """Check whether all the loaded boxes are still on the board."""
        _, stable = observe(self.data, self.loaded)
        return stable

    def is_done(self) -> bool:
        """Check whether the task is over, because all the boxes were loaded or because one of them fell."""
        return len(self.loaded) == len(BOXES) or not self.is_stable()

    def reward(self) -> float:
        """
        Get the reward at the end of the task. It is 1 if all the boxes are on the board. If a box fell, it is 0, or
        with partial credit, the fraction of the boxes that were loaded before that.
        """
        if self.is_stable():
            return 1.0
        return (len(self.loaded) - 1) / len(BOXES) if self.partial_credit else 0.0

    def _settle(self, chunk: int = 25):
        """Simulate until a box falls or everything stops moving, up to the settle time."""
        if self.renderer is not None:
            return self._record()
        for steps in range(chunk, self.settle_steps + 1, chunk):
            mujoco.mj_step(self.model, self.data, nstep=chunk)  # other threads can run during this call
            at_rest = steps > 4 * chunk and abs(self.data.qvel).max() < 0.02
            if at_rest or not self.is_stable():
                break

    def _record(self, duration: float = 1.6):
        """Simulate for a fixed time and record it."""
        for _ in range(round(duration * 25)):
            mujoco.mj_step(self.model, self.data, nstep=10)
            self.renderer.update_scene(self.data, camera="frontview")
            self.frames.append(self.renderer.render().copy())

    def _put(self, box: str, position: np.ndarray, rotation: np.ndarray):
        quat = np.empty(4)
        mujoco.mju_mat2Quat(quat, rotation.flatten())
        self.data.joint(box + "_joint").qpos = np.concatenate([position, quat])
        self.data.joint(box + "_joint").qvel = 0
