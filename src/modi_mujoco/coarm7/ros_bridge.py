# Copyright 2026 Enactic, Inc.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Adapted for MODI CoArm7 and EG2. Control a local MuJoCo simulation with ROS 2 joint position or torque topics."""

import argparse
import time
from contextlib import nullcontext
from functools import partial

import mujoco
import mujoco.viewer
import numpy as np

from .launch import add_scene_arguments, configure_cell, initialize_pose, scene_path


def is_position_servo(model, i):
    """Identify joint position servos, excluding integrated velocity actuators."""
    gain = model.actuator_gainprm[i, 0]
    return (
        model.actuator_trntype[i] == mujoco.mjtTrn.mjTRN_JOINT
        and model.actuator_dyntype[i] != mujoco.mjtDyn.mjDYN_INTEGRATOR
        and model.actuator_gaintype[i] == mujoco.mjtGain.mjGAIN_FIXED
        and model.actuator_biastype[i] == mujoco.mjtBias.mjBIAS_AFFINE
        and gain > 0
        and model.actuator_biasprm[i, 1] == -gain
    )


def _arm_actuator(model, name):
    """Resolve a hinge actuator and its command limits in radians or N·m."""
    joint = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, name)
    if joint < 0 or model.jnt_type[joint] != mujoco.mjtJoint.mjJNT_HINGE:
        raise ValueError(f"Missing arm hinge joint: {name}")
    matches = np.flatnonzero(
        (model.actuator_trntype == mujoco.mjtTrn.mjTRN_JOINT) & (model.actuator_trnid[:, 0] == joint)
    )
    if len(matches) != 1:
        raise ValueError(f"Expected one joint actuator for {name}")
    actuator = int(matches[0])
    if model.actuator_gear[actuator, 0] != 1:
        raise ValueError(f"Expected unit gear for {name}")

    low, high = -np.inf, np.inf
    if model.actuator_ctrllimited[actuator]:
        low, high = model.actuator_ctrlrange[actuator]
    if is_position_servo(model, actuator):
        mode = "position"
    elif (
        model.actuator_dyntype[actuator] == mujoco.mjtDyn.mjDYN_NONE
        and model.actuator_gaintype[actuator] == mujoco.mjtGain.mjGAIN_FIXED
        and model.actuator_gainprm[actuator, 0] == 1
        and model.actuator_biastype[actuator] == mujoco.mjtBias.mjBIAS_NONE
    ):
        mode = "torque"
    else:
        raise ValueError(f"Expected a position servo or direct torque motor for {name}")
    return actuator, mode, low, high


class ArmSimulation:
    """Resolve named arm actuators and advance physics without teleporting joints."""

    def __init__(self, xml, keyframe=None, *, walls=False, no_sheet=False):
        """Load the model and resolve the active arm command interface."""
        self.model = model = mujoco.MjModel.from_xml_path(str(xml))
        configure_cell(model, walls, no_sheet)
        self.data = data = mujoco.MjData(model)
        initialize_pose(model, data, keyframe)

        self.arms = {}
        modes = set()
        for side, prefix in (("left", "L"), ("right", "R")):
            specs = [_arm_actuator(model, f"{prefix}_joint{i}") for i in range(1, 8)]
            ids, arm_modes, low, high = zip(*specs)
            modes.update(arm_modes)
            self.arms[side] = (list(ids), low, high)
            grip, kind, lower, upper = _arm_actuator(model, f"{prefix}_4C2_r_1_joint")
            if kind != "position":
                raise ValueError("EG2 requires position control")
            self.arms[side + "_gripper"] = ([grip], [lower], [upper])
        if len(modes) != 1:
            raise ValueError("All arm joints must use the same command mode")
        self.mode = modes.pop()
        scalar_joints = [
            j
            for j in range(model.njnt)
            if model.joint(j).name.startswith(("L_", "R_"))
            and int(model.jnt_type[j])
            in (int(mujoco.mjtJoint.mjJNT_HINGE), int(mujoco.mjtJoint.mjJNT_SLIDE))
            and mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_JOINT, j)
        ]
        self.names = [mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_JOINT, j) for j in scalar_joints]
        self.qpos = model.jnt_qposadr[scalar_joints]
        self.dofs = model.jnt_dofadr[scalar_joints]

    def command(self, side, values):
        """Validate an entire arm message before updating any actuator targets."""
        values = np.asarray(values, dtype=float)
        actuators, low, high = self.arms[side]
        if values.shape != (len(actuators),) or not np.all(np.isfinite(values)):
            raise ValueError(f"Expected {len(actuators)} finite values for {side}")
        self.data.ctrl[actuators] = np.clip(values, low, high)

    def joint_state(self, message, stamp):
        """Fill a JointState with scalar joint feedback from MuJoCo."""
        message.header.stamp = stamp
        message.name = self.names
        message.position = self.data.qpos[self.qpos].tolist()
        message.velocity = self.data.qvel[self.dofs].tolist()
        message.effort = self.data.qfrc_actuator[self.dofs].tolist()
        return message


def main():
    """Run the simulator and its command and feedback topics in one process."""
    parser = argparse.ArgumentParser(description=__doc__)
    add_scene_arguments(parser)
    parser.add_argument("--headless", action="store_true", help="Run without the native viewer")
    parser.add_argument(
        "--state-rate",
        type=float,
        default=100.0,
        metavar="HZ",
        help="Joint states per simulated second (default: 100)",
    )
    parser.add_argument(
        "--publish-clock",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Publish MuJoCo time on /clock after each physics step (default: on)",
    )
    try:
        import rclpy
        from rclpy.executors import ExternalShutdownException
        from rclpy.qos import QoSProfile, ReliabilityPolicy
        from rclpy.utilities import remove_ros_args
        from rosgraph_msgs.msg import Clock
        from sensor_msgs.msg import JointState
        from std_msgs.msg import Float64MultiArray
    except ModuleNotFoundError as error:
        parser.exit(
            2,
            f"Missing ROS 2 dependency ({error.name}). "
            "Source ROS 2 and use a Python interpreter matching rclpy.\n",
        )

    args = parser.parse_args(remove_ros_args()[1:])
    if not np.isfinite(args.state_rate) or args.state_rate <= 0:
        parser.error("--state-rate must be a positive finite number in Hz")
    # Use integer ROS nanoseconds to keep fractional rates aligned to simulation time.
    rate_num, rate_den = args.state_rate.as_integer_ratio()
    slot_denominator = rate_den * 1_000_000_000
    try:
        simulation = ArmSimulation(
            scene_path(args), args.keyframe, walls=args.walls, no_sheet=args.no_sheet
        )
    except ValueError as error:
        parser.error(str(error))
    model, data = simulation.model, simulation.data
    if args.state_rate > 1 / model.opt.timestep:
        parser.error("--state-rate exceeds physics rate")

    rclpy.init()
    node = rclpy.create_node("modi_mujoco")

    def receive(side, message):
        try:
            simulation.command(side, message.data)
        except ValueError as error:
            node.get_logger().warning(str(error), throttle_duration_sec=2.0)

    try:
        states = node.create_publisher(JointState, "joint_states", 1)
        clock_pub = None
        if args.publish_clock:
            qos = QoSProfile(depth=1, reliability=ReliabilityPolicy.BEST_EFFORT)
            clock_pub = node.create_publisher(Clock, "/clock", qos)
        for side in simulation.arms:
            topic = (
                f"{side}_position_controller/commands"
                if side.endswith("_gripper")
                else f"{side}_forward_{simulation.mode}_controller/commands"
            )
            node.create_subscription(
                Float64MultiArray,
                topic,
                partial(receive, side),
                1,
            )

        viewer_context = (
            nullcontext(None) if args.headless else mujoco.viewer.launch_passive(model, data)
        )
        with viewer_context as viewer:
            if viewer is not None:
                with viewer.lock():
                    viewer.cam.lookat[:] = model.stat.center
                    viewer.cam.distance = model.stat.extent
                    viewer.cam.azimuth = model.vis.global_.azimuth
                    viewer.cam.elevation = model.vis.global_.elevation
            last_state_slot = None
            next_view = deadline = time.monotonic()
            while rclpy.ok() and (viewer is None or viewer.is_running()):
                with viewer.lock() if viewer is not None else nullcontext():
                    rclpy.spin_once(node, timeout_sec=0)
                    mujoco.mj_step(model, data)
                    sim_ns = round(data.time * 1_000_000_000)
                    clock = Clock()
                    clock.clock.sec, clock.clock.nanosec = divmod(sim_ns, 1_000_000_000)
                    if clock_pub is not None:
                        clock_pub.publish(clock)
                    state_slot = sim_ns * rate_num // slot_denominator
                    if state_slot != last_state_slot:
                        states.publish(simulation.joint_state(JointState(), clock.clock))
                        last_state_slot = state_slot
                now = time.monotonic()
                if viewer is not None and now >= next_view:
                    viewer.sync()
                    next_view = now + 1 / 60
                deadline = max(deadline + model.opt.timestep, now)
                time.sleep(max(0, deadline - time.monotonic()))
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        node.destroy_node()
        rclpy.try_shutdown()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
