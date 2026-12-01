# syntax=docker/dockerfile:1
FROM registry.cookcloud.ru/base_images/ros2-base-humble-amd64:v1.0.1@sha256:4d4a184901f154849d59477a077ce507f31fdf63b8bedd8caea460607eec243d AS dependencies

USER root
RUN apt-get update \
    && apt-get install -y --no-install-recommends \
       python3-scipy python3-opencv ros-humble-navigation2 \
       ros-humble-rmw-cyclonedds-cpp ros-humble-tf2-ros-py \
    && rm -rf /var/lib/apt/lists/*
ENV RMW_IMPLEMENTATION=rmw_cyclonedds_cpp OPENBLAS_NUM_THREADS=1 \
    PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 HOME=/tmp

FROM dependencies
COPY go1-t4/node.py go1-t4/odometry.py /opt/go1-t4/
COPY go1-t5/aruco_node.py go1-t5/explorer.py go1-t5/grid.py go1-t5/launch.py \
     go1-t5/nav2.yaml go1-t5/navigate.xml go1-t5/explore.xml go1-t5/unsupported.xml /opt/go1-t5/
COPY --chmod=0755 go1-t5/entrypoint.sh /entrypoint.sh
ENV PYTHONPATH=/opt/go1-t4
USER ros
WORKDIR /tmp
ENTRYPOINT ["/entrypoint.sh"]
CMD ["ping"]
