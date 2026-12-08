"""Control policies from Tutorial 03 (Low-level Control).

Most of the code below is copied from the Tut03 notebook. It holds the `Policy`
base class, the constant and proportional end-effector control policies, and the
box-pushing policy, which reads the box's position from the simulation. The only
change is the box-pushing policy's home configuration, which comes from the robot's
home keyframe because this tutorial mounts the robot differently than Tut03.

`PerceptionBoxPushPolicy` at the end is new. It runs the same box-pushing policy
on an estimate of the box's position, such as one computed from camera images.
"""

from abc import ABC, abstractmethod
from collections.abc import Callable

import mediapy as media
import mujoco
import numpy as np

from .scene import UR_PREFIX


class Policy(ABC):
    """
    Abstract base class for control policies in MuJoCo.

    Args:
        model (mujoco.MjModel): The MuJoCo model object.
    """

    def __init__(self, model: mujoco.MjModel):
        self.model = model

    @abstractmethod
    def set_control(self, data: mujoco.MjData):
        """
        Set the control inputs for the actuators in the data object.
        Args:
            data (mujoco.MjData): The MuJoCo data object.
        """
        pass

def run_and_render_policy(model: mujoco.MjModel,
                          data: mujoco.MjData,
                          policy: Policy,
                          duration: float,
                          framerate: int,
                          camera: str = "frontview"):

    """
    Run a simulation with the given policy and render the result as a video.

    Args:
        model (mujoco.MjModel): The MuJoCo model object.
        data (mujoco.MjData): The MuJoCo data object.
        policy (Policy): The control policy to use.
        duration (float): The duration of the simulation in seconds.
        framerate (int): The framerate for rendering the video in Hz.
        camera (str): The name of the camera to use for rendering. Defaults to "frontview".
    """
    mujoco.mj_resetData(model, data)  # Reset state and time.

    frames = []
    with mujoco.Renderer(model) as renderer:
        while data.time < duration:
            policy.set_control(data)

            mujoco.mj_step(model, data)

            if len(frames) < data.time * framerate:
                renderer.update_scene(data, camera=camera)
                pixels = renderer.render()
                frames.append(pixels)

    media.show_video(frames, fps=framerate)


class ConstantControlPolicy(Policy):
    def __init__(self, model: mujoco.MjModel, control_value: list[float]):
        super().__init__(model)
        self.control_value = control_value

    def set_control(self, data: mujoco.MjData):
        data.ctrl[:] = self.control_value


# returns a numpy array of shape (3,)
def get_ee_pos(data: mujoco.MjData) -> np.ndarray:
    """
    Get the end-effector's position from the simulation data.

    Args:
        data (mujoco.MjData): The MuJoCo data object.

    Returns:
        np.ndarray: The end-effector's position as a numpy array of shape (3,).
    """
    # find the site named "attachment_site"
    ee_attachment_site_data = data.site(UR_PREFIX + 'attachment_site')

    # use `xpos` to get the attachment site's position in world coordinates
    ee_3d_pos = ee_attachment_site_data.xpos

    return ee_3d_pos.copy()


def compute_site_jacobian(model: mujoco.MjModel, data: mujoco.MjData, site_name: str) -> np.ndarray:
    """
    Compute the Jacobian of a site with respect to the robot's joint positions.

    Args:
        model (mujoco.MjModel): The MuJoCo model object.
        data (mujoco.MjData): The MuJoCo data object.
        site_name (str): The name of the site.

    Returns:
        np.ndarray: The positional Jacobian matrix of shape (3, n), where n is the number of DOFs in the model (`model.nv`).
    """
    # find the site id
    site_id = model.site(site_name).id

    # positional Jacobian placeholder
    jacp = np.empty((3, model.nv))

    # compute the Jacobian using mujoco.mj_jacSite
    mujoco.mj_jacSite(model, data, jacp, None, site_id)

    return jacp  # return only the position Jacobian


def compute_ur5e_ee_jacobian(model: mujoco.MjModel, data: mujoco.MjData) -> np.ndarray:
    """
    Compute the Jacobian of the UR5e's end-effector with respect to the robot's joint positions.

    Args:
        model (mujoco.MjModel): The MuJoCo model object.
        data (mujoco.MjData): The MuJoCo data object.

    Returns:
        np.ndarray: The positional Jacobian matrix of shape (3, 6), where 6 is the number of UR5e joints.
    """
    # UR5e body names in the order they appear in the MJCF
    ur5e_body_names = [
        'shoulder_link',
        'upper_arm_link',
        'forearm_link',
        'wrist_1_link',
        'wrist_2_link',
        'wrist_3_link'
    ]

    # get the DOF indices for the UR5e bodies
    ur5e_dof_indices = []
    for body_name in ur5e_body_names:
        body_name = UR_PREFIX + body_name  # add attachment prefix
        body = model.body(body_name)

        # get the DOF indices for this body
        # NOTE: it is enough to use `dofadr` without defining this range if all bodies are 1-DOF
        #       as is the case for the UR5e because all joints are 1-DOF. This code covers the general
        #       case where `dofadr` is only the starting index of the body's DOFs.
        body_dofs_start = body.dofadr[0]  # output is a list of length 1
        body_dofs_end = body_dofs_start + body.dofnum[0]  # contiguous range of DOFs
        body_dofs = list(range(body_dofs_start, body_dofs_end))
        ur5e_dof_indices.extend(body_dofs)

    # compute the full Jacobian for the attachment site
    full_jacobian = compute_site_jacobian(model, data, UR_PREFIX + "attachment_site")

    # extract only the columns corresponding to the UR5e bodies
    ur5e_jacobian = full_jacobian[:, ur5e_dof_indices]

    return ur5e_jacobian


class ProportionalEEPositionControlPolicy(Policy):
    def __init__(self, model: mujoco.MjModel, target_ee_pos: np.ndarray, kp: float):
        super().__init__(model)
        self.target_ee_pos = target_ee_pos
        self.kp = kp

    def set_control(self, data: mujoco.MjData):
        # get current end-effector position
        current_ee_pos = get_ee_pos(data)

        # compute position error
        pos_error = self.target_ee_pos - current_ee_pos

        # compute desired end-effector velocity using proportional control
        desired_ee_vel = self.kp * pos_error

        # compute the Jacobian for the UR5e's end-effector
        jacobian = compute_ur5e_ee_jacobian(self.model, data)

        # compute joint velocities using the pseudo-inverse of the Jacobian
        joint_velocities = np.linalg.pinv(jacobian) @ desired_ee_vel

        # integrate joint velocities to get new joint positions
        dt = self.model.opt.timestep
        current_joint_positions = data.qpos[7:]  # only last 6 DOFs are the UR5e's joints
        new_joint_positions = current_joint_positions + joint_velocities * dt

        # set the control inputs to the new joint positions
        data.ctrl[:] = new_joint_positions


class TargetCOMTrackingPolicy(ProportionalEEPositionControlPolicy):
    def __init__(self, model: mujoco.MjModel, target_body_name: str, kp: float):
        super().__init__(model, target_ee_pos=np.zeros(3), kp=kp)
        self.target_body_name = target_body_name
        self.kp = kp

    def set_control(self, data: mujoco.MjData):
        # update the target end-effector position to the current COM of the target body
        self.target_ee_pos = data.body(self.target_body_name).xpos

        # call the parent class's set_control method to perform the control
        super().set_control(data)


class BoxPushPolicy(Policy):
    def __init__(self, model: mujoco.MjModel):
        super().__init__(model)

        # a policy to take the robot to its home configuration
        # our robot is mounted differently than in tutorial 3, so we take its home configuration from the keyframe
        self.home_config_policy = ConstantControlPolicy(model, model.key(UR_PREFIX + 'home').ctrl)

        # a policy to move the end-effector slightly to the side of the box's COM
        red_box_model_entity = model.body("red_box")  # find box entity in the model
        red_box_pos = red_box_model_entity.pos  # get box position (origin of the body frame)
        red_box_half_width = model.geom_size[red_box_model_entity.geomadr[0]][1]  # box half-width along the Y-axis (geom sizes are half-extents)
        offset = np.array([0, red_box_half_width + 0.05, 0])  # offset along the Y-axis
        box_side_target = red_box_pos + offset  # target position to the side of the box
        self.move_to_box_side_policy = ProportionalEEPositionControlPolicy(model, box_side_target, 1000)

        # a policy to move the end-effector to the box's COM
        self.box_tracking_policy = TargetCOMTrackingPolicy(model, "red_box", 1000)

        # divide the task into stages
        # 0. go home
        # 1. go to the side of the box
        # 2. push the box off the table
        # 3. return home
        self.stage = 0  # 0: go home, 1: go to box side, 2: push box, 3: return home


    def set_control(self, data: mujoco.MjData):
        if self.stage == 0:
            self.stage0(data)
        elif self.stage == 1:
            self.stage1(data)
        elif self.stage == 2:
            self.stage2(data)
        elif self.stage == 3:
            self.stage3(data)
        else:
            raise ValueError(f"Invalid stage: {self.stage}")

    def stage0(self, data: mujoco.MjData):
        self.home_config_policy.set_control(data)
        if np.allclose(data.qpos[7:], self.home_config_policy.control_value, atol=1e-1):
            print("Reached home configuration. Moving to stage 1.")
            self.stage = 1

    def stage1(self, data: mujoco.MjData):
        self.move_to_box_side_policy.set_control(data)
        if np.allclose(get_ee_pos(data), self.move_to_box_side_policy.target_ee_pos, atol=1e-2):
            print("Reached side of the box. Moving to stage 2.")
            self.stage = 2

    def stage2(self, data: mujoco.MjData):
        self.box_tracking_policy.set_control(data)
        box_height = data.body('red_box').xpos[2]
        if box_height < data.geom('table_top').xpos[2]:  # if the box is below the table height
            print("Box pushed off the table. Moving to stage 3.")
            self.stage = 3

    def stage3(self, data: mujoco.MjData):
        # return to home configuration
        # continue until the end of the simulation
        self.home_config_policy.set_control(data)


class PerceptionBoxPushPolicy(BoxPushPolicy):
    """
    The box-pushing policy, but the box's position is estimated from camera images
    instead of read from the simulation.

    Args:
        model (mujoco.MjModel): The MuJoCo model object.
        camera (str): The name of the camera that captures the images.
        estimate_box_position (Callable[[np.ndarray, np.ndarray, str], np.ndarray | None]): Estimates
            the box's position from an RGB image, a depth image, and the name of the camera that
            captured them, or returns None if the box is not in view.
        camera_fps (float): How many images the camera captures per second. The policy keeps
            the last estimate in between.
    """

    def __init__(self, model: mujoco.MjModel, camera: str,
                 estimate_box_position: Callable[[np.ndarray, np.ndarray, str], np.ndarray | None],
                 camera_fps: float = 30):
        super().__init__(model)
        self.renderer = mujoco.Renderer(model)  # renders the camera's images
        self.camera = camera
        self.estimate_box_position = estimate_box_position
        self.camera_period = 1 / camera_fps
        self.next_image_time = 0.0
        self.box_pos = None  # latest estimate of the box's position

        # the same offset from the box as before, applied to the estimate
        red_box_half_width = model.geom_size[model.body("red_box").geomadr[0]][1]
        self.box_side_offset = np.array([0, red_box_half_width + 0.05, 0])

        # track the estimate instead of the box's true COM
        self.box_tracking_policy = ProportionalEEPositionControlPolicy(model, np.zeros(3), 1000)

    def capture_images(self, data: mujoco.MjData) -> tuple[np.ndarray, np.ndarray]:
        """Capture an RGB image and a depth image from the camera."""
        self.renderer.update_scene(data, camera=self.camera)
        rgb_image = self.renderer.render()
        self.renderer.enable_depth_rendering()
        depth_image = self.renderer.render()
        self.renderer.disable_depth_rendering()
        return rgb_image, depth_image

    def set_control(self, data: mujoco.MjData):
        # capture new images at the camera's framerate
        if data.time >= self.next_image_time:
            self.next_image_time += self.camera_period
            rgb_image, depth_image = self.capture_images(data)
            estimate = self.estimate_box_position(rgb_image, depth_image, self.camera)
            if estimate is not None:  # otherwise keep the last estimate
                self.box_pos = estimate

        super().set_control(data)

    def stage1(self, data: mujoco.MjData):
        # move to the side of the estimated box position
        self.move_to_box_side_policy.target_ee_pos = self.box_pos + self.box_side_offset
        super().stage1(data)

    def stage2(self, data: mujoco.MjData):
        # push toward the estimated box position
        self.box_tracking_policy.target_ee_pos = self.box_pos
        self.box_tracking_policy.set_control(data)
        if self.box_pos[2] < data.geom('table_top').xpos[2]:  # if the estimated box is below the table height
            print("Box pushed off the table. Moving to stage 3.")
            self.stage = 3
