#!/usr/bin/env python3
import os
from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch_ros.actions import Node

def generate_launch_description():
    # 获取包路径
    pkg_path = get_package_share_directory('openarm_joint_state_pkg')
    
    # 定义节点
    mujoco_sync_node = Node(
        package='openarm_joint_state_pkg',
        executable='openarm_joint_state_subscriber',
        name='mujoco_sync',
        output='screen',
        parameters=[]
    )
    
    vision_node = Node(
        package='openarm_joint_state_pkg',
        executable='openarm_vision_node',
        name='vision_node',
        output='screen',
        parameters=[]
    )
    
    grasp_node = Node(
        package='openarm_joint_state_pkg',
        executable='openarm_grasp_banana',
        name='grasp_node',
        output='screen',
        parameters=[]
    )
    
    # 可选的：启动RViz查看检测结果
    rviz_node = Node(
        package='rviz2',
        executable='rviz2',
        name='rviz2',
        arguments=['-d', os.path.join(pkg_path, 'config', 'vision_grasp.rviz')]
    )
    
    return LaunchDescription([
        mujoco_sync_node,
        vision_node,
        grasp_node,
        rviz_node
    ])