"""Publish IDs decoded from each current RGB frame."""

import json

import cv2
import numpy as np
import rclpy
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from rclpy.qos import QoSProfile
from sensor_msgs.msg import Image
from std_msgs.msg import String


CAMERAS = ('camera', 'camera_chin', 'camera_left', 'camera_right', 'camera_rearDown')
CONFIRMATION_WINDOW_NS = 350_000_000


def confirm_ids(current, stamp, last_seen):
    recent = {marker: seen for marker, seen in last_seen.items()
              if stamp - seen <= CONFIRMATION_WINDOW_NS}
    confirmed = sorted(marker for marker in current & recent.keys() if recent[marker] < stamp)
    for marker in current:
        recent[marker] = max(stamp, recent.get(marker, stamp))
    return confirmed, recent


class Detector(Node):
    def __init__(self):
        super().__init__('go1_aruco')
        cv2.setNumThreads(1)
        self.dictionary = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)
        self.parameters = cv2.aruco.DetectorParameters_create()
        self.parameters.adaptiveThreshWinSizeMax = 31
        self.parameters.errorCorrectionRate = 0.5
        self.last_seen = {}
        self.publisher = self.create_publisher(String, '/aruco/detections', 10)
        for camera in CAMERAS:
            self.create_subscription(Image, f'/{camera}/image_raw',
                                     lambda image, name=camera: self.detect(image, name),
                                     QoSProfile(depth=1))

    def detect(self, image, camera):
        if (image.encoding != 'rgb8' or not image.width or not image.height
                or image.step < 3 * image.width or len(image.data) != image.step * image.height):
            return
        now = self.get_clock().now().nanoseconds
        stamp = image.header.stamp.sec * 10**9 + image.header.stamp.nanosec
        if now and stamp and now - stamp > CONFIRMATION_WINDOW_NS:
            return
        rows = np.frombuffer(image.data, np.uint8).reshape(image.height, image.step)
        pixels = rows[:, :image.width * 3].reshape(image.height, image.width, 3)
        gray = cv2.cvtColor(pixels, cv2.COLOR_RGB2GRAY)
        _, ids, _ = cv2.aruco.detectMarkers(gray, self.dictionary, parameters=self.parameters)
        current = set(ids.ravel().tolist()) if ids is not None else set()
        confirmed, self.last_seen[camera] = confirm_ids(current, stamp, self.last_seen.get(camera, {}))
        if confirmed:
            self.publisher.publish(String(data=json.dumps({'ids': confirmed})))


def main():
    rclpy.init()
    node = Detector()
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == '__main__':
    main()
