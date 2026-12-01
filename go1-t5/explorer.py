"""ROS adapter for live mapping and a NavigateToPose exploration action."""

import math
import time
from array import array
from collections import deque
from threading import Event, Lock

import numpy as np
import rclpy
from action_msgs.msg import GoalStatus
from geometry_msgs.msg import PoseStamped, PoseWithCovarianceStamped, TransformStamped
from map_msgs.msg import OccupancyGridUpdate
from nav2_msgs.action import NavigateToPose
from nav_msgs.msg import OccupancyGrid, Odometry
from rclpy.action import ActionClient, ActionServer, CancelResponse, GoalResponse
from rclpy.callback_groups import ReentrantCallbackGroup
from rclpy.executors import ExternalShutdownException, MultiThreadedExecutor
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile, qos_profile_sensor_data
from rclpy.time import Time
from scipy.spatial.transform import Rotation
from sensor_msgs.msg import LaserScan
from tf2_ros import Buffer, TransformBroadcaster, TransformException, TransformListener

from grid import Grid
from odometry import SCAN_OFFSET, rotation_2d, scan_points


def yaw_of(rotation):
    return math.atan2(rotation[1, 0], rotation[0, 0])


def rotation_of(q):
    return Rotation.from_quat([q.x, q.y, q.z, q.w])


class Explorer(Node):
    def __init__(self):
        super().__init__('go1_explorer')
        self.grid = Grid()
        self.lock = Lock()
        self.active = False
        self.moving = False
        self.position = None
        self.odom = None
        self.initial = None
        self.translation = np.zeros(2)
        self.yaw_offset = 0.0
        self.scans = deque(maxlen=8)
        self.last_scan = -1
        self.scans_mapped = 0
        self.map_ready = False
        self.last_full_map = None
        self.published_map = None
        self.transform = TransformBroadcaster(self)
        self.buffer = Buffer(node=self)
        self.listener = TransformListener(self.buffer, self)
        self.maps = self.create_publisher(
            OccupancyGrid, '/map', QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL))
        self.map_updates = self.create_publisher(OccupancyGridUpdate, '/map_updates', 10)
        self.create_subscription(Odometry, '/odom', self.on_odom, qos_profile_sensor_data)
        self.create_subscription(LaserScan, '/scan', self.scans.append, qos_profile_sensor_data)
        self.create_subscription(PoseWithCovarianceStamped, '/initialpose', self.on_initial, 10)
        self.create_timer(0.20, self.update_map)
        self.create_timer(0.50, self.publish_map)
        group = ReentrantCallbackGroup()
        self.nav2 = ActionClient(self, NavigateToPose, '/t5/nav2_goal', callback_group=group)
        self.server = ActionServer(
            self, NavigateToPose, '/navigate_to_pose', self.navigate,
            goal_callback=self.on_goal, cancel_callback=lambda _: CancelResponse.ACCEPT,
            callback_group=group)

    def on_initial(self, message):
        if message.header.frame_id != 'map':
            return
        pose = message.pose.pose
        position = np.array([pose.position.x, pose.position.y])
        try:
            yaw = yaw_of(rotation_of(pose.orientation).as_matrix())
        except ValueError:
            return
        if not np.isfinite(position).all() or not math.isfinite(yaw):
            return
        with self.lock:
            if not self.moving:
                self.initial = position, yaw
                self.apply_initial()

    def apply_initial(self):
        if self.odom is None or self.initial is None:
            return
        position, yaw = self.initial
        current_xy, current_yaw = self.odom
        self.yaw_offset = yaw - current_yaw
        self.translation = position - rotation_2d(self.yaw_offset) @ current_xy
        self.position = position
        self.grid = Grid()
        self.scans.clear()
        self.scans_mapped = 0
        self.map_ready = False
        self.last_full_map = None
        self.published_map = None
        self.initial = None

    def on_odom(self, message):
        pose = message.pose.pose
        xy = np.array([pose.position.x, pose.position.y])
        yaw = yaw_of(rotation_of(pose.orientation).as_matrix())
        with self.lock:
            self.odom = xy, yaw
            self.apply_initial()
            self.position = rotation_2d(self.yaw_offset) @ xy + self.translation
            transform = TransformStamped()
            transform.header.stamp = message.header.stamp
            transform.header.frame_id = 'map'
            transform.child_frame_id = 'odom'
            transform.transform.translation.x, transform.transform.translation.y = self.translation.tolist()
            transform.transform.rotation.z = math.sin(self.yaw_offset / 2)
            transform.transform.rotation.w = math.cos(self.yaw_offset / 2)
            self.transform.sendTransform(transform)

    def update_map(self):
        for scan in reversed(self.scans):
            stamp = Time.from_msg(scan.header.stamp)
            if stamp.nanoseconds <= self.last_scan:
                return
            try:
                tf = self.buffer.lookup_transform('odom', 'trunk', stamp).transform
            except TransformException:
                continue
            attitude = rotation_of(tf.rotation)
            yaw = yaw_of(attitude.as_matrix())
            tilt = (Rotation.from_euler('z', -yaw) * attitude).as_matrix()
            hits = scan_points(np.asarray(scan.ranges), scan.angle_min, scan.angle_increment,
                               scan.range_min, scan.range_max, tilt)
            hits = hits[np.isfinite(hits).all(axis=1)]
            with self.lock:
                trunk = (rotation_2d(self.yaw_offset) @ [tf.translation.x, tf.translation.y]
                         + self.translation)
                rotation = rotation_2d(yaw + self.yaw_offset)
                sensor = trunk + rotation @ (tilt @ SCAN_OFFSET)[:2]
                self.grid.update(trunk, sensor, trunk + hits @ rotation.T)
                if len(hits):
                    self.scans_mapped += 1
            self.last_scan = stamp.nanoseconds
            return

    def publish_map(self):
        now = self.get_clock().now()
        with self.lock:
            if self.scans_mapped < 5:
                return
            full = self.last_full_map is None or now.nanoseconds - self.last_full_map >= 5_000_000_000
            if full:
                grid = self.grid.occupancy()
                self.published_map = grid
                self.last_full_map = now.nanoseconds
            else:
                x0, y0, x1, y1 = self.grid.bounds
                window = np.s_[y0:y1, x0:x1]
                grid = self.grid.occupancy(window)
                old_grid = self.published_map[window]
                rows, cols = np.nonzero(old_grid != grid)
                if not len(rows):
                    return
                ymin, ymax = rows.min(), rows.max() + 1
                xmin, xmax = cols.min(), cols.max() + 1
                old_grid[:] = grid
                update = OccupancyGridUpdate()
                update.header.frame_id = 'map'
                update.header.stamp = now.to_msg()
                update.x, update.y = int(x0 + xmin), int(y0 + ymin)
                update.width, update.height = int(xmax - xmin), int(ymax - ymin)
                update.data = array('b', grid[ymin:ymax, xmin:xmax].tobytes())
        if not full:
            self.map_updates.publish(update)
            return
        message = OccupancyGrid()
        message.header.frame_id = 'map'
        message.header.stamp = now.to_msg()
        message.info.resolution = Grid.resolution
        message.info.height = message.info.width = Grid.size
        message.info.origin.position.x = message.info.origin.position.y = Grid.origin
        message.info.origin.orientation.w = 1.0
        message.data = array('b', grid.tobytes())
        self.maps.publish(message)
        with self.lock:
            self.map_ready = True

    def on_goal(self, request):
        pose = request.pose.pose
        q = pose.orientation
        values = [pose.position.x, pose.position.y, pose.position.z, q.x, q.y, q.z, q.w]
        if (request.pose.header.frame_id != 'map' or not np.isfinite(values).all()
                or not 0.5 < np.linalg.norm(values[3:]) < 1.5
                or max(abs(pose.position.x), abs(pose.position.y)) >= -Grid.origin):
            return GoalResponse.REJECT
        with self.lock:
            if self.active:
                return GoalResponse.REJECT
            self.active = True
        return GoalResponse.ACCEPT

    def wait_for(self, future, handle, timeout, sim_timeout=None):
        event = Event()
        future.add_done_callback(lambda _: event.set())
        deadline = time.monotonic() + timeout
        sim_start = self.get_clock().now().nanoseconds
        while rclpy.ok() and time.monotonic() < deadline:
            if event.wait(0.10):
                return future.result()
            if handle.is_cancel_requested:
                break
            if sim_timeout is not None and self.get_clock().now().nanoseconds - sim_start > sim_timeout * 1e9:
                break
        return None

    def drive(self, handle, pose, final):
        request = NavigateToPose.Goal()
        request.pose = pose
        request.behavior_tree = ('/opt/go1-t5/navigate.xml' if final else '/opt/go1-t5/explore.xml')

        def forward(message):
            if not handle.is_active or handle.is_cancel_requested:
                return
            feedback = message.feedback
            if not final:
                target = handle.request.pose.pose.position
                current = feedback.current_pose.pose.position
                feedback.distance_remaining = math.hypot(target.x - current.x, target.y - current.y)
            handle.publish_feedback(feedback)

        pending = self.nav2.send_goal_async(request, feedback_callback=forward)
        child = self.wait_for(pending, handle, 10)
        if child is None:
            def cancel_late(future):
                accepted = future.result()
                if accepted.accepted:
                    accepted.cancel_goal_async()
            pending.add_done_callback(cancel_late)
            return False
        if not child.accepted:
            return False
        reply = self.wait_for(child.get_result_async(), handle, 900, sim_timeout=160 if final else 100)
        if reply is None:
            child.cancel_goal_async()
            return False
        self.get_logger().info(f'Nav2 status={reply.status} at ({pose.pose.position.x:.2f}, '
                               f'{pose.pose.position.y:.2f})')
        return reply.status == GoalStatus.STATUS_SUCCEEDED

    def navigate(self, handle):
        target = handle.request.pose.pose.position
        goal = np.array([target.x, target.y])
        visited = deque(maxlen=80)
        failed = deque(maxlen=12)
        final_attempts = 0
        recovery_since = None
        try:
            while rclpy.ok() and not handle.is_cancel_requested:
                now = self.get_clock().now().nanoseconds
                while failed and failed[0][0] <= now:
                    failed.popleft()
                if not self.nav2.server_is_ready():
                    waypoint, final = None, False
                else:
                    with self.lock:
                        position = self.position
                        waypoint, final = (self.grid.choose(position, goal, visited,
                                                           allow_final=final_attempts < 2,
                                                           failed=[point for _, point in failed])
                                           if position is not None and self.map_ready else (None, False))
                        if waypoint is not None:
                            self.moving = True
                if waypoint is None:
                    if recovery_since is None:
                        recovery_since = now
                    if now - recovery_since > 20_000_000_000:
                        self.get_logger().warning('No reachable goal or unexplored frontier')
                        break
                    time.sleep(0.35)
                    continue
                pose = PoseStamped()
                pose.header.frame_id = 'map'
                # Nav2 resolves time zero against the latest transform.
                pose.pose.position.x, pose.pose.position.y = waypoint.tolist()
                if final:
                    pose.pose.orientation = handle.request.pose.pose.orientation
                else:
                    direction = np.arctan2(*(waypoint - position)[::-1])
                    pose.pose.orientation.z = math.sin(direction / 2)
                    pose.pose.orientation.w = math.cos(direction / 2)
                self.get_logger().info(f'{"Goal" if final else "Frontier"} at '
                                       f'({waypoint[0]:.2f}, {waypoint[1]:.2f})')
                success = self.drive(handle, pose, final)
                if final and success:
                    handle.succeed()
                    return NavigateToPose.Result()
                if final:
                    final_attempts += 1
                elif success:
                    visited.append(waypoint)
                    final_attempts = 0
                else:
                    failed.append((self.get_clock().now().nanoseconds + 4_000_000_000, waypoint))
                if success:
                    recovery_since = None
                else:
                    now = self.get_clock().now().nanoseconds
                    if recovery_since is None:
                        recovery_since = now
                    if now - recovery_since > 20_000_000_000:
                        self.get_logger().warning('No navigation progress after unsuccessful goals')
                        break
                    time.sleep(1)
            if handle.is_cancel_requested:
                handle.canceled()
            else:
                handle.abort()
            return NavigateToPose.Result()
        finally:
            with self.lock:
                self.moving = False
                self.active = False


def main():
    rclpy.init()
    node = Explorer()
    executor = MultiThreadedExecutor(num_threads=4)
    executor.add_node(node)
    try:
        executor.spin()
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        rclpy.try_shutdown()
        executor.shutdown()
        node.destroy_node()


if __name__ == '__main__':
    main()
