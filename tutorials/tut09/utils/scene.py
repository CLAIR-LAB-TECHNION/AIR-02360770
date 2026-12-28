"""Scene construction for the Tut09 notebook (MCTS for Robots).

The scene is the table from the previous tutorials with four boxes and a balance
board. The robot is the UR5e, with a Robotiq 2F85 gripper to pick up the boxes. Both come from the MuJoCo Menagerie.
"""

import mujoco
import numpy as np

UR_PREFIX = "ur5e/"
GRIPPER_PREFIX = "gripper/"

BOXES = ["red", "green", "blue", "yellow"]
BOX_SIZE = 0.05  # edge length in meters

SLOTS = [-3, -2, -1, 1, 2, 3]  # places on the board, counted from its center
SLOT_SPACING = 0.1             # distance between neighboring slots in meters

FULL, EMPTY = 0.3, 0.1  # weights of a full box and an empty box in kg

TILT_UNIT = 3.25  # degrees. one unit is the approximate tilt when only an empty box is on the board, in slot 1


def build_scene_spec(scene_path: str, robot_path: str = None, gripper_path: str = None) -> mujoco.MjSpec:
    """Load the table scene and attach the UR5e robot and its gripper to it.

    Args:
        scene_path (str): Path to the scene's MJCF file.
        robot_path (str): Path to the robot's MJCF file. Without it, the scene has no robot.
        gripper_path (str): Path to the gripper's MJCF file.

    Returns:
        mujoco.MjSpec: The combined spec. Call `compile()` on it to get the model.
    """
    # MjSpec.from_file picks a loader by file extension and does not recognize .mjcf,
    # so we read the scene file ourselves and parse its contents
    with open(scene_path) as f:
        scene_spec = mujoco.MjSpec.from_string(f.read())
    if robot_path is None:
        return scene_spec

    robot_spec = mujoco.MjSpec.from_file(robot_path)
    gripper_spec = mujoco.MjSpec.from_file(gripper_path)

    # use the scene's solver options for the attached models too, so they don't conflict
    for spec in (robot_spec, gripper_spec):
        spec.option.integrator = scene_spec.option.integrator
        spec.option.cone = scene_spec.option.cone
        spec.option.impratio = scene_spec.option.impratio

    # create a mount (body + site) in the parent where the robot should attach
    mount = scene_spec.worldbody.add_body(name="mount", pos=[0.0, 0.0, 0.72], xyaxes=[0, -1, 0, 1, 0, 0])
    mount_site = mount.add_site(name="mount_site", pos=[0, 0, 0])

    # attach the robot to the mount, and the gripper to the robot (the prefixes rename attached elements)
    scene_spec.attach(robot_spec, site=mount_site, prefix=UR_PREFIX)
    scene_spec.attach(gripper_spec, site=UR_PREFIX + "attachment_site", prefix=GRIPPER_PREFIX)

    return scene_spec


def reset(model: mujoco.MjModel, data: mujoco.MjData):
    """Move the robot to its home configuration and all the boxes back to the table."""
    mujoco.mj_resetDataKeyframe(model, data, model.key(UR_PREFIX + "home").id)
    mujoco.mj_forward(model, data)


def set_empty_box(model: mujoco.MjModel, empty_box: str):
    """Make one box empty and the other boxes full."""
    for box in BOXES:
        weight = EMPTY if box == empty_box else FULL
        body = model.body(box)
        body.mass = weight
        body.inertia = weight * BOX_SIZE ** 2 / 6  # a solid cube
    mujoco.mj_setConst(model, mujoco.MjData(model))  # update the constants that depend on the weights


def slot_pose(data: mujoco.MjData, slot: int, height: float = 0.0) -> tuple[np.ndarray, np.ndarray]:
    """Get the pose of a box that rests on a slot of the board, which may be tilted.

    Args:
        data (mujoco.MjData): The MuJoCo data object.
        slot (int): One of `SLOTS`.
        height (float): Extra height above the board in meters.

    Returns:
        tuple[np.ndarray, np.ndarray]: The position of the box's center and its rotation matrix.
    """
    board = data.body("board")
    rotation = board.xmat.reshape(3, 3).copy()
    thickness = data.model.geom("board_geom").size[2]
    offset = np.array([0, slot * SLOT_SPACING, thickness + BOX_SIZE / 2 + height])
    return board.xpos + rotation @ offset, rotation


def get_tilt(data: mujoco.MjData) -> float:
    """Get the tilt of the board in degrees. It is positive when the board leans toward the positive slots."""
    return -np.degrees(data.joint("board_hinge").qpos[0])


def is_on_board(data: mujoco.MjData, box: str) -> bool:
    """Check whether a box is on the board, in any slot or between them."""
    board = data.body("board")
    # the position of the box relative to the center of the board: across it, along it, and above it
    across, along, above = board.xmat.reshape(3, 3).T @ (data.body(box).xpos - board.xpos)
    return abs(across) < 0.03 and abs(along) < 0.34 and 0.02 < above < 0.045  # in meters


def observe(data: mujoco.MjData, loaded: dict[str, int]) -> tuple[int, bool]:
    """
    Look at the board. This is everything that the robot can observe, on the real board and in the planner's simulator.

    Args:
        data (mujoco.MjData): The MuJoCo data object.
        loaded (dict[str, int]): The boxes that were loaded so far, and the slot of each one.

    Returns:
        tuple[int, bool]:
            - The tilt of the board, rounded to units of `TILT_UNIT` degrees. It is positive when the board leans to the
              right, toward the positive slots.
            - Whether the load is stable, i.e., all the loaded boxes are still on the board.
    """
    tilt = round(get_tilt(data) / TILT_UNIT)
    stable = all(is_on_board(data, box) for box in loaded)
    return tilt, stable
