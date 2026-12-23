#!/usr/bin/env python3
"""只向本机的仿真关节接口收发消息。物理循环无渲染依赖。"""
from pathlib import Path
import time

from ament_index_python.packages import get_package_share_directory
import rclpy
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from sensor_msgs.msg import JointState

from sim import CoArm7


class Bridge(Node):
    def __init__(self):
        super().__init__('coarm7_mujoco')
        path = Path(get_package_share_directory('coarm7_mujoco'))
        self.sim = CoArm7(path / 'scenes/pedestal.xml')
        self.publisher = self.create_publisher(JointState, '/coarm7/mujoco/state', 1)
        self.create_subscription(JointState, '/coarm7/mujoco/command', self.command, 1)
        self.frame = JointState()
        self.frame.name = self.sim.joints
        self.last_stamp = 0
        self.last_receive = None
        # 每次推进约 5 毫秒，回传约 200 Hz。慢机器不整段追赶过期目标。
        self.steps = max(1, round(0.005 / self.sim.model.opt.timestep))
        self.create_timer(self.steps * self.sim.model.opt.timestep, self.tick)
        self.get_logger().info('MuJoCo loaded: 16 actuators, 26 measured joints')

    def command(self, msg):
        stamp = msg.header.stamp.sec * 10**9 + msg.header.stamp.nanosec
        age = self.get_clock().now().nanoseconds - stamp
        if (stamp <= self.last_stamp or age < -20_000_000 or age > 250_000_000 or
                not self.sim.command(msg.name, msg.position)):
            self.get_logger().warn('Dropped stale or invalid command', throttle_duration_sec=3.0)
            return
        self.last_stamp = stamp
        self.last_receive = time.monotonic()

    def tick(self):
        if self.last_receive is not None and time.monotonic() - self.last_receive > 0.35:
            self.sim.hold()
            self.last_receive = None
            self.get_logger().warn('Command timeout: holding measured joint positions')
        self.sim.step(self.steps)
        self.frame.position, self.frame.velocity = self.sim.feedback()
        self.frame.header.stamp = self.get_clock().now().to_msg()
        self.publisher.publish(self.frame)


def main():
    rclpy.init()
    bridge = Bridge()
    try:
        rclpy.spin(bridge)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        bridge.destroy_node()
        rclpy.try_shutdown()


if __name__ == '__main__':
    main()
