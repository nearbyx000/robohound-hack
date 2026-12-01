#!/bin/bash
set -e
case "${1:-ping}" in
    ping)
        printf '%s\n' '{"protocol_version":"1.0","supported_tasks":["T5"],"self_trained_rl":false,"preferred_speed_mps":null}'
        ;;
    T5)
        source /opt/ros/humble/setup.bash
        export ROS_LOG_DIR="${ROS_LOG_DIR:-/tmp/ros-log}"
        exec ros2 launch /opt/go1-t5/launch.py 1>&2
        ;;
    *)
        printf 'unsupported mode: %s\n' "$1" >&2
        exit 64
        ;;
esac
