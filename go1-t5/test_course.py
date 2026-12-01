"""External public-course check. Uses truth only to measure the result."""

import argparse
import json
import math
import time

import rclpy
from action_msgs.msg import GoalStatus
from geometry_msgs.msg import PoseWithCovarianceStamped
from nav2_msgs.action import NavigateToPose
from nav_msgs.msg import Odometry
from rclpy.action import ActionClient
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile, qos_profile_sensor_data
from std_msgs.msg import Bool, String


class Trial(Node):
    def __init__(self):
        super().__init__('go1_t5_public_trial')
        self.client = ActionClient(self, NavigateToPose, '/navigate_to_pose')
        self.ready = False
        self.truth = None
        self.detected = set()
        self.initial = self.create_publisher(PoseWithCovarianceStamped, '/initialpose', 10)
        self.create_subscription(Bool, '/go1_ready', self.on_ready,
                                 QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL))
        self.create_subscription(Odometry, '/odom/ground_truth', self.on_truth, qos_profile_sensor_data)
        self.create_subscription(String, '/aruco/detections', self.on_detection, 10)

    def on_ready(self, message):
        self.ready = message.data

    def on_truth(self, message):
        self.truth = message.pose.pose

    def on_detection(self, message):
        self.detected.update(json.loads(message.data)['ids'])

    def wait(self, condition, timeout):
        deadline = time.monotonic() + timeout
        while not condition() and time.monotonic() < deadline:
            rclpy.spin_once(self, timeout_sec=0.25)
        return condition()

    def run(self, args):
        if not self.wait(lambda: self.ready and self.truth is not None and
                         self.client.server_is_ready() and self.initial.get_subscription_count(), 80):
            raise TimeoutError('Course, public ground truth or Nav2 action are not ready')
        initial = PoseWithCovarianceStamped()
        initial.header.frame_id = 'map'
        initial.pose.pose.position.x, initial.pose.pose.position.y = args.start_x, args.start_y
        initial.pose.pose.orientation.z = math.sin(args.start_yaw / 2)
        initial.pose.pose.orientation.w = math.cos(args.start_yaw / 2)
        self.initial.publish(initial)
        request = NavigateToPose.Goal()
        request.pose.header.frame_id = 'map'
        request.pose.pose.position.x, request.pose.pose.position.y = args.x, args.y
        request.pose.pose.orientation.z = math.sin(args.yaw / 2)
        request.pose.pose.orientation.w = math.cos(args.yaw / 2)
        accepted = self.client.send_goal_async(request)
        if not self.wait(accepted.done, 20) or not accepted.result().accepted:
            raise RuntimeError('NavigateToPose goal was not accepted')
        goal = accepted.result()
        result = goal.get_result_async()
        status = GoalStatus.STATUS_UNKNOWN
        if self.wait(result.done, args.timeout):
            status = result.result().status
        else:
            cancellation = goal.cancel_goal_async()
            self.wait(cancellation.done, 10)
        rclpy.spin_once(self, timeout_sec=0.25)
        pose = self.truth
        error = math.hypot(pose.position.x - args.x, pose.position.y - args.y)
        q = pose.orientation
        yaw = math.atan2(2 * (q.w*q.z + q.x*q.y), 1 - 2 * (q.y*q.y + q.z*q.z))
        heading_error = abs(math.remainder(yaw - args.yaw, 2*math.pi))
        within_pose_tolerance = error <= 0.5 and heading_error <= math.pi / 6
        print(json.dumps({'status': status, 'position_error_m': error,
                          'yaw_error_deg': math.degrees(heading_error),
                          'within_pose_tolerance': within_pose_tolerance,
                          'detected_ids': sorted(self.detected),
                          'position': [pose.position.x, pose.position.y]}), flush=True)
        return 0 if status == GoalStatus.STATUS_SUCCEEDED and within_pose_tolerance else 1


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--x', type=float, default=22.7)
    parser.add_argument('--y', type=float, default=0.0)
    parser.add_argument('--yaw', type=float, default=0.0)
    parser.add_argument('--start-x', type=float, default=0.0)
    parser.add_argument('--start-y', type=float, default=0.0)
    parser.add_argument('--start-yaw', type=float, default=0.0)
    parser.add_argument('--timeout', type=float, default=900.0)
    args = parser.parse_args()
    rclpy.init(args=[])
    test = Trial()
    try:
        return test.run(args)
    finally:
        test.destroy_node()
        rclpy.try_shutdown()


if __name__ == '__main__':
    raise SystemExit(main())
