#!/usr/bin/env python3
import rclpy
from rclpy.node import Node
import cv2
import numpy as np
from cv_bridge import CvBridge
from sensor_msgs.msg import Image
from geometry_msgs.msg import PointStamped
from tf2_ros import Buffer, TransformListener
from tf2_geometry_msgs import do_transform_point
import math

class OpenArmVisionNode(Node):
    def __init__(self):
        super().__init__("openarm_vision_node")
        
        # 1. 初始化参数
        self.bridge = CvBridge()
        self.tf_buffer = Buffer()
        self.tf_listener = TransformListener(self.tf_buffer, self)
        
        # 2. 相机内参（假设值，需要根据实际相机校准）
        self.camera_matrix = np.array([
            [525.0, 0.0, 320.0],
            [0.0, 525.0, 240.0],
            [0.0, 0.0, 1.0]
        ], dtype=np.float32)
        
        # 3. 香蕉颜色范围（HSV空间）
        # 黄色香蕉的HSV范围
        self.lower_yellow = np.array([20, 100, 100])
        self.upper_yellow = np.array([30, 255, 255])
        
        # 4. 订阅和发布
        # 订阅RGB图像
        self.image_sub = self.create_subscription(
            Image,
            "/camera/color/image_raw",  # 从MuJoCo同步节点发布的图像
            self.image_callback,
            10
        )
        
        # 发布检测到的香蕉位置
        self.banana_position_pub = self.create_publisher(
            PointStamped,
            "/detected_banana_position",  # 新的话题，用于发布检测结果
            10
        )
        
        # 发布调试图像
        self.debug_image_pub = self.create_publisher(
            Image,
            "/debug/banana_detection",
            10
        )
        
        # 5. 手眼标定参数（相机到机器人基座的变换）
        # 注意：这些参数需要根据实际标定结果修改
        # 这里使用简化的固定变换，假设相机在机器人基座上方
        self.camera_to_base_transform = None
        
        self.get_logger().info("OpenArm视觉节点已启动，等待相机图像...")
    
    def estimate_camera_to_base_transform(self):
        """估计相机到机器人基座的变换"""
        try:
            # 尝试从TF获取变换
            transform = self.tf_buffer.lookup_transform(
                "openarm_body_link0",  # 机器人基座
                "camera_link",         # 相机链接
                rclpy.time.Time(),
                timeout=rclpy.duration.Duration(seconds=5.0)
            )
            self.camera_to_base_transform = transform
            self.get_logger().info("成功获取相机到基座的TF变换")
        except Exception as e:
            self.get_logger().warning(f"无法从TF获取相机变换: {e}")
            # 使用默认变换（根据你的MuJoCo场景设置）
            # 这个变换需要根据你的相机安装位置调整
            self.get_logger().info("使用默认相机变换")
    
    def image_callback(self, msg):
        """处理相机图像，检测香蕉并计算位置"""
        try:
            # 1. 转换图像为OpenCV格式
            cv_image = self.bridge.imgmsg_to_cv2(msg, "bgr8")
            
            # 2. 检测香蕉
            banana_position_pixel, debug_image = self.detect_banana(cv_image)
            
            if banana_position_pixel is not None:
                # 3. 计算香蕉在相机坐标系中的3D位置
                # 这里需要深度信息，假设已知香蕉在桌面上（Z=0.406m）
                banana_camera_position = self.pixel_to_camera_3d(
                    banana_position_pixel,
                    depth=0.406  # 假设已知深度（桌子高度+香蕉半径）
                )
                
                # 4. 转换到机器人基座坐标系
                banana_base_position = self.camera_to_base(banana_camera_position)
                
                if banana_base_position is not None:
                    # 5. 发布检测结果
                    self.publish_detection(banana_base_position)
                    
                    # 6. 发布调试图像
                    self.publish_debug_image(debug_image, banana_position_pixel)
                    
                    self.get_logger().info(
                        f"检测到香蕉位置: ({banana_base_position.point.x:.3f}, "
                        f"{banana_base_position.point.y:.3f}, "
                        f"{banana_base_position.point.z:.3f})"
                    )
            
        except Exception as e:
            self.get_logger().error(f"图像处理错误: {e}")
    
    def detect_banana(self, image):
        """使用颜色分割检测香蕉"""
        # 1. 转换为HSV颜色空间
        hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
        
        # 2. 创建黄色掩码
        mask = cv2.inRange(hsv, self.lower_yellow, self.upper_yellow)
        
        # 3. 形态学操作（去噪）
        kernel = np.ones((5, 5), np.uint8)
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)  # 开运算去除小噪声
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel) # 闭运算填充小孔
        
        # 4. 查找轮廓
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        
        if contours:
            # 找到最大轮廓（假设香蕉是最大的黄色物体）
            largest_contour = max(contours, key=cv2.contourArea)
            
            # 计算轮廓的矩和中心
            M = cv2.moments(largest_contour)
            if M["m00"] > 0:
                cx = int(M["m10"] / M["m00"])
                cy = int(M["m01"] / M["m00"])
                
                # 5. 创建调试图像
                debug_image = image.copy()
                
                # 绘制轮廓
                cv2.drawContours(debug_image, [largest_contour], -1, (0, 255, 0), 2)
                
                # 绘制中心点
                cv2.circle(debug_image, (cx, cy), 5, (0, 0, 255), -1)
                cv2.putText(debug_image, f"Center: ({cx}, {cy})", 
                          (cx + 10, cy - 10), 
                          cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 2)
                
                # 计算边界框
                x, y, w, h = cv2.boundingRect(largest_contour)
                cv2.rectangle(debug_image, (x, y), (x + w, y + h), (255, 0, 0), 2)
                
                # 显示检测状态
                cv2.putText(debug_image, "Banana Detected", (10, 30),
                          cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
                
                return (cx, cy), debug_image
        
        # 如果没有检测到香蕉
        debug_image = image.copy()
        cv2.putText(debug_image, "No Banana Detected", (10, 30),
                   cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)
        
        return None, debug_image
    
    def pixel_to_camera_3d(self, pixel_coords, depth):
        """将像素坐标和深度转换为相机坐标系中的3D点"""
        cx, cy = pixel_coords
        
        # 相机内参
        fx = self.camera_matrix[0, 0]
        fy = self.camera_matrix[1, 1]
        cx_camera = self.camera_matrix[0, 2]
        cy_camera = self.camera_matrix[1, 2]
        
        # 计算3D坐标
        x = (cx - cx_camera) * depth / fx
        y = (cy - cy_camera) * depth / fy
        z = depth
        
        return (x, y, z)
    
    def camera_to_base(self, camera_position):
        """将相机坐标系中的点转换到机器人基座坐标系"""
        if self.camera_to_base_transform is None:
            self.estimate_camera_to_base_transform()
        
        if self.camera_to_base_transform is None:
            self.get_logger().warning("无法进行坐标变换：相机到基座变换未定义")
            return None
        
        try:
            # 创建相机坐标系中的点
            point_camera = PointStamped()
            point_camera.header.stamp = self.get_clock().now().to_msg()
            point_camera.header.frame_id = "camera_link"
            point_camera.point.x = camera_position[0]
            point_camera.point.y = camera_position[1]
            point_camera.point.z = camera_position[2]
            
            # 转换到基座坐标系
            point_base = do_transform_point(point_camera, self.camera_to_base_transform)
            
            return point_base
        except Exception as e:
            self.get_logger().error(f"坐标变换错误: {e}")
            return None
    
    def publish_detection(self, point):
        """发布检测到的香蕉位置"""
        point.header.stamp = self.get_clock().now().to_msg()
        point.header.frame_id = "openarm_body_link0"  # 机器人基座坐标系
        self.banana_position_pub.publish(point)
    
    def publish_debug_image(self, image, pixel_coords):
        """发布调试图像"""
        try:
            # 添加坐标信息到调试图像
            if pixel_coords:
                cx, cy = pixel_coords
                cv2.putText(image, f"Pixel: ({cx}, {cy})", (10, 60),
                          cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
            
            # 转换为ROS图像消息
            debug_msg = self.bridge.cv2_to_imgmsg(image, "bgr8")
            debug_msg.header.stamp = self.get_clock().now().to_msg()
            debug_msg.header.frame_id = "camera_link"
            self.debug_image_pub.publish(debug_msg)
        except Exception as e:
            self.get_logger().error(f"发布调试图像错误: {e}")

def main(args=None):
    rclpy.init(args=args)
    node = OpenArmVisionNode()
    
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    
    node.destroy_node()
    rclpy.shutdown()

if __name__ == "__main__":
    main()