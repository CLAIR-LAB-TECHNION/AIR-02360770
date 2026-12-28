"""The robot's skills for the Tut09 notebook (MCTS for Robots).

`load_box` picks up a box and places it on the board. It combines the tools from the
previous tutorials. Inverse kinematics turns poses into configurations, OMPL plans
collision-free paths between them, and position control follows the paths.

Every function that moves the robot accepts the options of `step_simulation`, and returns
a list with everything that was recorded during the motion, such as video frames.
"""

import time
from collections.abc import Callable
from copy import deepcopy
from typing import Any

import mujoco
import numpy as np
from ompl import base as ob
from ompl import geometric as og
from ompl import util as ou
from ur_analytic_ik import ur5e

from .scene import BOXES, GRIPPER_PREFIX, UR_PREFIX, slot_pose

ou.setLogLevel(ou.LOG_ERROR)  # OMPL logs every query by default

GRIPPER_LENGTH = 0.156  # from the robot's end-effector to the point between the fingertips
CLEARANCE = 0.12        # approach and retreat from this height above a target
SAFETY_MARGIN = 0.02    # keep this distance from the boxes and the board while moving between them
MAX_JOINT_SPEED = 1.5   # rad/s. the real UR5e can move twice as fast
CONTROL_PERIOD = 0.02   # seconds between control updates
SERVO_DELAY = 0.2       # the servos follow their target with this delay in seconds (their damping divided by their stiffness)
FRAMERATE = 25          # frames per second

# the gripper faces down, and its fingers open across the board so that they don't hit neighboring boxes
FACE_DOWN_ROTATION = np.array([[0, 1, 0], [1, 0, 0], [0, 0, -1]])


#################### Simulation ####################


def step_simulation(model: mujoco.MjModel, data: mujoco.MjData, record: Callable[[mujoco.MjData], Any] = None,
                    clock: Callable[[mujoco.MjData], None] = None) -> list:
    """
    Simulate one control period.

    Args:
        model (mujoco.MjModel): The MuJoCo model object.
        data (mujoco.MjData): The MuJoCo data object.
        record (Callable[[mujoco.MjData], Any]): What to record while the robot is moving, for example a function that
            renders an image. If given, it is called `FRAMERATE` times per second of simulation.
        clock (Callable[[mujoco.MjData], None]): A clock from `start_real_time_clock`. If given, the simulation runs
            at the speed of a real robot instead of as fast as possible.

    Returns:
        list: Everything that `record` returned during this control period.
    """
    frames_before = int(data.time * FRAMERATE + 1e-6)
    mujoco.mj_step(model, data, nstep=round(CONTROL_PERIOD / model.opt.timestep))

    frames = []
    if record is not None and int(data.time * FRAMERATE + 1e-6) > frames_before:
        frames.append(record(data))
    if clock is not None:
        clock(data)
    return frames


def start_real_time_clock(data: mujoco.MjData) -> Callable[[mujoco.MjData], None]:
    """
    Create a clock that slows the simulation down to the speed of a real robot. Without it, the simulation runs as fast
    as possible, and a motion that takes a real robot 6 seconds is over in a fraction of a second.

    Args:
        data (mujoco.MjData): The MuJoCo data object. The clock starts from its current time.

    Returns:
        Callable[[mujoco.MjData], None]: A function that sleeps until as much time has passed in the real world as in
            the simulation. The functions that move the robot call it after every control period.
    """
    start = time.perf_counter() - data.time

    def clock(data: mujoco.MjData):
        time.sleep(max(0, start + data.time - time.perf_counter()))

    return clock


def wait(model: mujoco.MjModel, data: mujoco.MjData, duration: float, **options) -> list:
    """
    Continue the simulation while the robot stands still. The boxes and the board can still move during this time.

    Args:
        model (mujoco.MjModel): The MuJoCo model object.
        data (mujoco.MjData): The MuJoCo data object.
        duration (float): How long to wait, in seconds of simulation.
        **options: Options for `step_simulation`, such as `record` and `clock`.

    Returns:
        list: Everything that was recorded while waiting.
    """
    frames = []
    for _ in range(round(duration / CONTROL_PERIOD)):
        frames += step_simulation(model, data, **options)
    return frames


#################### Inverse kinematics ####################


def get_configuration(model: mujoco.MjModel, data: mujoco.MjData) -> np.ndarray:
    """Get the current joint positions of the robot."""
    return data.qpos[get_joint_addresses(model)].copy()


def get_joint_addresses(model: mujoco.MjModel) -> list[int]:
    """Find the robot's joints in `qpos`."""
    joints = [model.joint(i) for i in range(model.njnt)]
    return [joint.qposadr[0] for joint in joints if joint.name.startswith(UR_PREFIX)]


def compute_ik(model: mujoco.MjModel, data: mujoco.MjData, position: np.ndarray,
               rotation: np.ndarray = np.eye(3), near: np.ndarray = None) -> np.ndarray:
    """
    Find a configuration that puts the point between the fingertips at a position, with the gripper facing down.

    Args:
        model (mujoco.MjModel): The MuJoCo model object.
        data (mujoco.MjData): The MuJoCo data object.
        position (np.ndarray): The target position in the world frame.
        rotation (np.ndarray): The rotation matrix of the object to grasp. The gripper is aligned with it.
        near (np.ndarray): Out of all solutions, choose the closest one to this configuration. The default is
            the robot's home configuration.

    Returns:
        np.ndarray: The joint positions.
    """
    mount = data.body("mount")
    mount_rotation = mount.xmat.reshape(3, 3)
    if near is None:
        near = model.key(UR_PREFIX + "home").qpos[get_joint_addresses(model)]

    solutions = []
    for flip in (1, -1):  # the two fingers are the same, so turning the gripper by 180 degrees gives the same grasp
        ee_rotation = rotation @ FACE_DOWN_ROTATION @ np.diag([flip, flip, 1])
        ee_position = position - GRIPPER_LENGTH * ee_rotation[:, 2]

        # ur-analytic-ik expects the pose in the frame of the robot's base
        pose = np.eye(4)
        pose[:3, :3] = mount_rotation.T @ ee_rotation
        pose[:3, 3] = mount_rotation.T @ (ee_position - mount.xpos)
        for q in ur5e.inverse_kinematics(pose):
            solutions.append(near + (q - near + np.pi) % (2 * np.pi) - np.pi)  # the turn of each joint closest to `near`

    if not solutions:
        raise ValueError(f"the robot cannot reach {position}")
    return min(solutions, key=lambda q: np.linalg.norm(q - near))


#################### Motion planning ####################


class ValidityChecker(ob.StateValidityChecker):
    """Checks that the robot, and the box it holds, do not collide with anything."""

    def __init__(self, state_info: ob.SpaceInformation, model: mujoco.MjModel, data: mujoco.MjData, held_box: str = None):
        super().__init__(state_info)
        # the robot never follows a path perfectly, so in this copy of the model the boxes and the board
        # already collide when something gets too close to them
        self.model = deepcopy(model)
        for name in BOXES + ["board"]:
            self.model.geom(name + "_geom").margin = SAFETY_MARGIN
        self.data = mujoco.MjData(self.model)
        self.data.qpos[:] = data.qpos

        self.joint_addresses = get_joint_addresses(model)
        self.held_box = held_box
        if held_box is not None:
            # the held box moves with the end-effector, so we keep its pose relative to it
            ee, box = data.site(UR_PREFIX + "attachment_site"), data.body(held_box)
            ee_rotation = ee.xmat.reshape(3, 3)
            self.box_position = ee_rotation.T @ (box.xpos - ee.xpos)
            self.box_rotation = ee_rotation.T @ box.xmat.reshape(3, 3)

    def isValid(self, state: ob.State) -> bool:
        self.data.qpos[self.joint_addresses] = [state[i] for i in range(6)]
        mujoco.mj_kinematics(self.model, self.data)
        if self.held_box is not None:
            self.move_held_box()
        mujoco.mj_comPos(self.model, self.data)
        mujoco.mj_collision(self.model, self.data)
        return not self.robot_collision()

    def move_held_box(self):
        ee = self.data.site(UR_PREFIX + "attachment_site")
        ee_rotation = ee.xmat.reshape(3, 3)
        quat = np.empty(4)
        mujoco.mju_mat2Quat(quat, (ee_rotation @ self.box_rotation).flatten())
        self.data.joint(self.held_box + "_joint").qpos = [*(ee.xpos + ee_rotation @ self.box_position), *quat]
        mujoco.mj_kinematics(self.model, self.data)

    def robot_collision(self) -> bool:
        for contact in self.data.contact:
            names = [self.model.body(self.model.geom(geom).bodyid[0]).name for geom in (contact.geom1, contact.geom2)]
            if not any(name.startswith((UR_PREFIX, GRIPPER_PREFIX)) or name == self.held_box for name in names):
                continue  # for example, a box on the table
            if all(name.startswith(GRIPPER_PREFIX) or name == self.held_box for name in names):
                continue  # the gripper touches itself and the box it holds
            return True
        return False


def plan_motion(model: mujoco.MjModel, data: mujoco.MjData, goal_q: np.ndarray, held_box: str = None,
                time_limit: float = 2.0) -> list[np.ndarray]:
    """
    Plan a collision-free path from the robot's current configuration to a goal configuration with RRT-Connect.

    Args:
        model (mujoco.MjModel): The MuJoCo model object.
        data (mujoco.MjData): The MuJoCo data object.
        goal_q (np.ndarray): The goal configuration.
        held_box (str): The box that the robot is holding, if any.
        time_limit (float): The time limit for planning in seconds.

    Returns:
        list[np.ndarray]: The waypoints of the path.
    """
    start_q = get_configuration(model, data)

    # define the state space
    state_space = ob.RealVectorStateSpace(6)
    bounds = ob.RealVectorBounds(6)
    for i in range(6):
        bounds.setLow(i, min(start_q[i], goal_q[i]) - 0.7)
        bounds.setHigh(i, max(start_q[i], goal_q[i]) + 0.7)
    state_space.setBounds(bounds)

    # define which configurations are valid
    state_info = ob.SpaceInformation(state_space)
    state_info.setStateValidityChecker(ValidityChecker(state_info, model, data, held_box))
    state_info.setStateValidityCheckingResolution(0.01)
    state_info.setup()

    # define the planning problem
    start_state, goal_state = ob.State(state_space), ob.State(state_space)
    for i in range(6):
        start_state[i], goal_state[i] = float(start_q[i]), float(goal_q[i])
    pdef = ob.ProblemDefinition(state_info)
    pdef.setStartAndGoalStates(start_state, goal_state)

    # solve it
    planner = og.RRTConnect(state_info)
    planner.setProblemDefinition(pdef)
    planner.setup()
    if planner.solve(time_limit).getStatus() != ob.PlannerStatus.EXACT_SOLUTION:
        raise RuntimeError("no collision-free path found")

    path = pdef.getSolutionPath()
    og.PathSimplifier(state_info).simplifyMax(path)
    return [np.array([path.getState(i)[j] for j in range(6)]) for i in range(path.getStateCount())]


#################### Control ####################


def execute_motion_plan(model: mujoco.MjModel, data: mujoco.MjData, waypoints: list[np.ndarray],
                        **options) -> list:
    """
    Follow the waypoints with position control, starting and stopping smoothly.

    The servos lag behind a moving target, so the arm would cut the corners of the path and could hit something.
    To stay on the path, we move the target ahead by the distance that the arm covers during this delay.
    """
    waypoints = np.array(waypoints)
    lengths = np.abs(np.diff(waypoints, axis=0)).max(axis=1)  # the joint that moves the most sets the pace
    distances = np.concatenate([[0], np.cumsum(lengths)])
    duration = max(1.5 * distances[-1] / MAX_JOINT_SPEED, 0.2)

    def position_at(t: float) -> np.ndarray:
        s = min(t / duration, 1.0)
        distance = distances[-1] * (3 * s ** 2 - 2 * s ** 3)
        return np.array([np.interp(distance, distances, waypoints[:, i]) for i in range(6)])

    frames = []
    for t in np.arange(CONTROL_PERIOD, duration + CONTROL_PERIOD, CONTROL_PERIOD):
        velocity = (position_at(t) - position_at(t - CONTROL_PERIOD)) / CONTROL_PERIOD
        data.ctrl[:6] = position_at(t) + SERVO_DELAY * velocity
        frames += step_simulation(model, data, **options)
    data.ctrl[:6] = waypoints[-1]
    return frames + wait(model, data, 0.2, **options)


def close_gripper(model: mujoco.MjModel, data: mujoco.MjData, **options) -> list:
    data.ctrl[6] = 255
    return wait(model, data, 0.5, **options)


def open_gripper(model: mujoco.MjModel, data: mujoco.MjData, **options) -> list:
    data.ctrl[6] = 0
    return wait(model, data, 0.5, **options)


#################### Skills ####################


def pick_up(model: mujoco.MjModel, data: mujoco.MjData, box: str, **options) -> list:
    """Pick up a box from the table."""
    box_position = data.body(box).xpos.copy()
    above_box_q = compute_ik(model, data, box_position + [0, 0, CLEARANCE])
    at_box_q = compute_ik(model, data, box_position, near=above_box_q)

    frames = execute_motion_plan(model, data, plan_motion(model, data, above_box_q), **options)
    frames += execute_motion_plan(model, data, [get_configuration(model, data), at_box_q], **options)
    frames += close_gripper(model, data, **options)
    frames += execute_motion_plan(model, data, [get_configuration(model, data), above_box_q], **options)
    return frames


def place_on_board(model: mujoco.MjModel, data: mujoco.MjData, box: str, slot: int, **options) -> list:
    """Place the box that the robot is holding on a slot of the board."""
    # align the box with the current tilt of the board
    above_slot_q = compute_ik(model, data, *slot_pose(data, slot, height=CLEARANCE))
    at_slot_q = compute_ik(model, data, *slot_pose(data, slot, height=0.004), near=above_slot_q)

    frames = execute_motion_plan(model, data, plan_motion(model, data, above_slot_q, held_box=box), **options)
    frames += execute_motion_plan(model, data, [get_configuration(model, data), at_slot_q], **options)
    frames += open_gripper(model, data, **options)
    frames += execute_motion_plan(model, data, [get_configuration(model, data), above_slot_q], **options)
    return frames + wait(model, data, 0.5, **options)  # let the board settle


def load_box(model: mujoco.MjModel, data: mujoco.MjData, box: str, slot: int, **options) -> list:
    """
    Pick up a box from the table and place it on a slot of the board.

    Args:
        model (mujoco.MjModel): The MuJoCo model object.
        data (mujoco.MjData): The MuJoCo data object.
        box (str): The box to load.
        slot (int): The slot to place it on.
        **options: Options for `step_simulation`, such as `record` and `clock`.

    Returns:
        list: Everything that was recorded during the motion.
    """
    frames = pick_up(model, data, box, **options)
    return frames + place_on_board(model, data, box, slot, **options)
