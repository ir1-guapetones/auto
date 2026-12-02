#!/usr/bin/env python3
import rclpy
from rclpy.node import Node

import numpy as np
import math as m
from cv_bridge import CvBridge
import cv2

from std_msgs.msg import Int32
from sensor_msgs.msg import Image, LaserScan
from geometry_msgs.msg import Twist
from nav_msgs.msg import Odometry
from tf_transformations import euler_from_quaternion

from road_perception.msg import TrafficSignArray

# Define global constants for traffic sign labels
SIGN_FORWARD = 0
SIGN_LEFT = 1
SIGN_RIGHT = 2
SIGN_STOP = 3
SIGN_EMPTY = -1

class AutonomousDrivingNode(Node):
    def __init__(self):
        super().__init__('autonomous_driving_node')
        # Declare parameters
        self.declare_parameters(
            namespace='',
            parameters=[
                ('traffic_signs_topic', '/road_perception/traffic_signs'),
                ('road_following_vel_topic', '/road_following/cmd_vel'),
                ('cmd_vel_topic', '/cmd_vel'),
                ('road_perception_ground_topic', '/road_perception/ground'),
                ('odom_topic', '/odom'),
                ('scan_topic', '/scan'),
                ('lidar_type', 's2'),
                ('simulation', True)
            ])
        # Get parameters
        traffic_signs_topic = self.get_parameter('traffic_signs_topic').value
        road_follow_velocity_topic = self.get_parameter('road_following_vel_topic').value
        cmd_vel_topic = self.get_parameter('cmd_vel_topic').value
        road_perception_ground_topic = self.get_parameter('road_perception_ground_topic').value
        odom_topic = self.get_parameter('odom_topic').value
        scan_topic_ = self.get_parameter('scan_topic').value
        self.lidar_type = self.get_parameter('lidar_type').value
        self.simulation = self.get_parameter('simulation').get_parameter_value().bool_value

        # Variables for callbacks
        self.pose = [0, 0, 0]  # x, y, yaw
        self.front_scan = []
        self.scan_uninitialized = True
        self.sign_lbl = SIGN_EMPTY
        self.sign_reads = [0, 0, 0, 0]
        self.sign_max = 0
        self.counter_no_signal = 0

        self.road_following_vel = Twist()
        self.vel_msg = Twist()

        # Used for image processing
        self.bridge = CvBridge()
        self.ground_image = None

        # odom for action terminating
        self.turning = False
        self.turn_blocked = False
        self.side_width = 45  # px of each image side analysed to start a turn


        # Subscribers
        road_ground_sub = self.create_subscription(Image, road_perception_ground_topic, self.ground_image_callback, 10)
        road_following_vel_sub = self.create_subscription(Twist, road_follow_velocity_topic, self.follow_road_callback, 10)
        traffic_sign_sub = self.create_subscription(TrafficSignArray, traffic_signs_topic, self.traffic_signs_callback, 10)
        odom_sub = self.create_subscription(Odometry, odom_topic, self.odom_callback, 10)
        scan_sub = self.create_subscription(LaserScan, scan_topic_, self.lidar_callback, 10)
        # Publishers
        self.vel_pub = self.create_publisher(Twist, cmd_vel_topic, 10)
        # Control Architecture
        self.create_timer(0.1, self.subsumption_architecture)

        # Print parameters
        self.get_logger().info(f"Simulation mode: {self.simulation}")

        self.get_logger().info(f">>>> Self Driving Node initialized <<<<")

    ##################################### Callbacks #####################################
        
    def odom_callback(self, msg):
        q = msg.pose.pose.orientation
        quaternion = [q.x, q.y, q.z, q.w]
        _, _, yaw = euler_from_quaternion(quaternion)

        self.pose[0] = msg.pose.pose.position.x
        self.pose[1] = msg.pose.pose.position.y
        self.pose[2] = yaw
        # useful for action terminating, salir de curva
        # self.get_logger().info(f"Odom Pose -> X: {self.pose[0]:.2f}, Y: {self.pose[1]:.2f}, Yaw: {m.degrees(self.pose[2]):.2f} deg")

    def lidar_callback(self, msg):            
        self.scan = msg.ranges
        if self.scan_uninitialized:
            self.scan_count = len(msg.ranges)
            self.max_range = msg.range_max
            self.min_range = msg.range_min
            self.scan_mid = self.scan_count // 2
            self.laser_Q1 = self.scan_mid//2
            self.laser_Q2 = self.scan_mid
            self.laser_Q3 = self.scan_mid//2 + self.scan_mid
            # self.get_logger().info("\n Laser info: \n \t > max_range: %.2f \n \t > scan_count: %d \n \t > anglemin: %.2f \n \t > angleinc: %.5f"%(scan_msg.range_max, self.scan_count, scan_msg.angle_min, scan_msg.angle_increment))
            # Compute bearings
            self.bearings = []
            for i in range(0, self.scan_count):
                angle = msg.angle_min + msg.angle_increment*i
                self.bearings.append(angle)
            self.scan_uninitialized = False
        
        if not self.scan_uninitialized:
            # Replace infinity values with max_range 
            self.scan = [x if x < self.max_range else self.max_range for x in msg.ranges]
            
            # Reorganize scan indexes to make it easier to work with. 
            # 0 index corresponds to the back side of the robot for both, scan and bearings
            if self.lidar_type == "s2":
                self.scan = [self.scan[i - self.scan_mid] for i in range(self.scan_count)]
            if self.lidar_type == "a1":
                self.scan = [self.scan[self.scan_mid-i] for i in range(self.scan_count)]
            
            # Filter scan to front only (180 degrees)
    
            for i in range(self.laser_Q1, self.laser_Q3):
                self.front_scan.append(self.scan[i])


            # Print scan len for debugging, remove later
            # self.get_logger().info(f"Lidar Front Scan Length: {len(self.front_scan)}")


    def traffic_signs_callback(self, msg):

        # Get the signal with the largest BBox 
        if msg.signs:
            max_sign = max(msg.signs, key=lambda s: s.bbox.size_x * s.bbox.size_y)
            self.sign_lbl = int(max_sign.class_num)
        else:
            self.sign_lbl = SIGN_EMPTY

        # Print detected sign label for debugging, remove later
        # self.get_logger().info(f"Detected Traffic Sign Label: {self.sign_lbl}")


    def ground_image_callback(self, msg):
        
        # Convert ROS Image message to OpenCV image
        self.ground_image = msg
        # Print image information, remove later
        # self.get_logger().info(f"Image width (columns): {image_width}, Image height (rows): {image_height}")
        # Print pixel info, remove later
        # self.get_logger().info(f"Pixel info: {cv_image[image_width//2, image_height//2]}")

        # Display the image for debugging
        # cv2.imshow("Ground Image", cv_image)
        # cv2.waitKey(1)

    def follow_road_callback(self, msg):
        self.road_following_vel = msg
        # Print received velocity for debugging, remove later
        # self.get_logger().info(f"Received Road Following Velocity -> Linear: {msg.linear.x:.2f}, Angular: {msg.angular.z:.2f}")

    def subsumption_architecture(self):
         
        # TODO
        th = 125 # when to girar

        # ------------------ BUFFER DE SIGNALS ------------------ 

        if self.sign_lbl == SIGN_EMPTY:         # no hay signal
            if self.sign_reads != [0, 0, 0, 0]: # recien pasada una signal 
                self.counter_no_signal +=1
                if self.counter_no_signal > 3: # evitar que perdidas de signal alteren el comportamiento
                    if (sum(self.sign_reads)) >10: # minimo de lecturas para evitar lecturas fugaces
                        self.sign_max = np.argmax(self.sign_reads) # signal con mayor conteo
                    self.sign_reads = [0, 0, 0, 0] # vaciar lista de lecturas de signals  
        elif self.sign_lbl != SIGN_EMPTY:
            self.counter_no_signal = 0
            self.sign_reads[self.sign_lbl] += 1 # sumar uno en la posicion correspondiente a la signal

        # ------------------ ACTION TAKING ------------------
        
        cv_image = None

        if self.ground_image is not None:
            cv_image = self.bridge.imgmsg_to_cv2(
                self.ground_image
            )

        if cv_image is not None:
            side = None
            if self.sign_max == SIGN_LEFT:
                side = "left"
            elif self.sign_max == SIGN_RIGHT:
                side = "right"

            if side is not None:
                direction = 1.0 if side == "left" else -1.0
                if not self.turning:
                    # Start turn: road ahead vanished in the side section of the image
                    side_max = self.img2vec(cv_image, side)
                    self.get_logger().info(f"Side max vec ({side}): {side_max}")
                    if side_max < th:
                        self.turning = True
                        self.turn_blocked = False
                else:
                    # End turn: road visible again in the whole image (same th as road_following)
                    front_max = self.img2vec(cv_image, "full")
                    self.get_logger().info(f"Front max vec: {front_max}")
                    if front_max < th:
                        self.turn_blocked = True  # confirm road was really lost before ending
                    elif self.turn_blocked:
                        self.turning = False
                        self.sign_max = SIGN_FORWARD

                if self.turning:
                    self.vel_msg.angular.z = 0.3 * direction
                    self.vel_msg.linear.x = 0.1
                else:
                    self.vel_msg.linear.x = self.road_following_vel.linear.x
                    self.vel_msg.angular.z = self.road_following_vel.angular.z

            elif self.sign_max == SIGN_STOP:
                pass

            else:
                self.vel_msg.linear.x = self.road_following_vel.linear.x
                self.vel_msg.angular.z = self.road_following_vel.angular.z

        self.get_logger().info(f"Lista de signals: {self.sign_reads}")
        self.get_logger().info("="*50)
        self.get_logger().info(f"Max signal: {self.sign_max}")
        self.get_logger().info("="*50)
        # Publish the final velocity command
        self.vel_pub.publish(self.vel_msg)

    # Helper functions

    def img2vec(self, img, side):
        """Max road distance (road_following style) over a section of the ground image.
        side: 'left' | 'right' | 'full'. Returns -1 if no black pixel found."""
        height, width = img.shape[:2]

        # Same crop as RoadFollowingNode: drop bottom 30 rows
        img = img[:height - 30, :]

        if side == "left":
            img = img[:, :self.side_width]
        elif side == "right":
            img = img[:, -self.side_width:]
        elif side == "full":
            img = img[:, 15:width - 15]
        else:
            raise ValueError("side must be 'left', 'right' or 'full'")

        mask = (img == 0)
        rev_mask = mask[::-1, :]
        valid = rev_mask.any(axis=0)
        if not np.any(valid):
            return -1

        rows = img.shape[0] - 1 - np.argmax(rev_mask, axis=0)
        vec = np.abs(240 - rows[valid])
        return int(vec.max())

# -------------------------
def main(args=None):
    rclpy.init(args=args)
    node = AutonomousDrivingNode()
    rclpy.spin(node)
    node.destroy_node()
    rclpy.shutdown()

if __name__ == "__main__":
    main()