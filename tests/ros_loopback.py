"""Live integration check. Use an isolated, localhost-only ROS domain."""

import os
import signal
import subprocess
import sys
import time
from collections import deque

import rclpy
from rclpy.qos import qos_profile_sensor_data
from rosgraph_msgs.msg import Clock
from sensor_msgs.msg import JointState
from std_msgs.msg import Float64MultiArray


def run(scene, mode):
    node = rclpy.create_node("modi_loopback")
    states = deque(maxlen=50)
    clocks = deque(maxlen=50)
    node.create_subscription(JointState, "joint_states", states.append, 10)
    node.create_subscription(Clock, "/clock", clocks.append, qos_profile_sensor_data)
    arm = node.create_publisher(Float64MultiArray, f"left_forward_{mode}_controller/commands", 1)
    grip = node.create_publisher(Float64MultiArray, "right_gripper_position_controller/commands", 1)
    process = subprocess.Popen(
        [sys.executable, "-m", "modi_mujoco.coarm7.ros_bridge", "--scene", scene, "--headless"]
    )
    try:
        deadline = time.monotonic() + 10
        next_send = 0
        while time.monotonic() < deadline:
            if process.poll() is not None:
                raise RuntimeError("Bridge exited early")
            if time.monotonic() > next_send:
                target = (
                    [0.06, -0.54, 0.0, -1.05, 0.0, 0.4, 0.0]
                    if mode == "position"
                    else [0.43] + [0.0] * 6
                )
                arm.publish(Float64MultiArray(data=target))
                grip.publish(Float64MultiArray(data=[0.31]))
                next_send = time.monotonic() + 0.05
            rclpy.spin_once(node, timeout_sec=0.01)
            if len(states) < 3 or len(clocks) < 3:
                continue
            state = states[-1]
            assert len(state.name) == 26
            i = state.name.index("L_joint1")
            feedback = state.position[i] if mode == "position" else state.effort[i]
            measured = state.position[state.name.index("R_4C2_r_1_joint")]
            if abs(feedback - target[0]) < 0.003 and abs(measured - 0.31) < 0.005:
                print(scene, mode, feedback, "EG2", measured, "clock", clocks[-1].clock)
                return
        raise RuntimeError(f"Timed out for {scene}, states={len(states)}, clocks={len(clocks)}")
    finally:
        if process.poll() is None:
            process.send_signal(signal.SIGINT)
            process.wait(timeout=5)
        node.destroy_node()


if __name__ == "__main__":
    if os.environ.get("ROS_LOCALHOST_ONLY") != "1" or not os.environ.get("ROS_DOMAIN_ID"):
        raise SystemExit("Set ROS_LOCALHOST_ONLY=1 and a dedicated ROS_DOMAIN_ID")
    rclpy.init()
    try:
        run("cell/demo", "position")
        run("effort", "torque")
    finally:
        rclpy.shutdown()
