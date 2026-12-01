from pathlib import Path

from launch import LaunchDescription
from launch.actions import EmitEvent, ExecuteProcess, RegisterEventHandler
from launch.event_handlers import OnProcessExit
from launch.events import Shutdown
from launch_ros.actions import Node


def generate_launch_description():
    root = Path(__file__).parent
    params = str(root / 'nav2.yaml')
    sim = {'use_sim_time': True}
    action_remaps = [
        (f'/navigate_to_pose/_action/{interface}', f'/t5/nav2_goal/_action/{interface}')
        for interface in ('send_goal', 'get_result', 'cancel_goal', 'feedback', 'status')
    ]
    processes = [
        ExecuteProcess(cmd=['python3', '/opt/go1-t4/node.py', '--ros-args', '-p', 'use_sim_time:=true']),
        ExecuteProcess(cmd=['python3', str(root / 'explorer.py'), '--ros-args', '-p', 'use_sim_time:=true']),
        ExecuteProcess(cmd=['python3', str(root / 'aruco_node.py'), '--ros-args', '-p', 'use_sim_time:=true']),
        Node(package='nav2_planner', executable='planner_server', name='planner_server', parameters=[params]),
        Node(package='nav2_controller', executable='controller_server', name='controller_server',
             parameters=[params]),
        Node(package='nav2_bt_navigator', executable='bt_navigator', name='bt_navigator', parameters=[params],
             remappings=action_remaps + [('/goal_pose', '/t5/unused_goal_pose')]),
        Node(package='nav2_lifecycle_manager', executable='lifecycle_manager', name='lifecycle_manager_navigation',
             parameters=[sim, {'autostart': True, 'node_names': [
                 'planner_server', 'controller_server', 'bt_navigator']}]),
    ]
    handlers = [
        RegisterEventHandler(OnProcessExit(target_action=process,
                                          on_exit=[EmitEvent(event=Shutdown(reason='T5 process exited'))]))
        for process in processes
    ]
    return LaunchDescription(handlers + processes)
