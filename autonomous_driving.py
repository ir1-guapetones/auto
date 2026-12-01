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
        self.yaw_prev = 0.0
        self.yaw_post = 0.0

        # Estado del giro
        self.counter_giro = 0   # frames seguidos con max_vec < th
        self.girando = False    # True una vez empezada la curva
        self.counter_stop = 0   # ticks que llevamos parados en STOP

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
            self.front_scan = []    # FIX: vaciar antes, si no crece sin limite
            for i in range(self.laser_Q1, self.laser_Q3):
                self.front_scan.append(self.scan[i])

    def traffic_signs_callback(self, msg):

        # Get the signal with the largest BBox
        if msg.signs:
            max_sign = max(msg.signs, key=lambda s: s.bbox.size_x * s.bbox.size_y)
            self.sign_lbl = int(max_sign.class_num)
        else:
            self.sign_lbl = SIGN_EMPTY

    def ground_image_callback(self, msg):
        self.ground_image = msg

    def follow_road_callback(self, msg):
        self.road_following_vel = msg

    def subsumption_architecture(self):

        th = 125            # cuando girar
        yaw_th = m.pi/2.5     # cuando dejar de girar
        n_confirm = 3       # frames seguidos para confirmar que la carretera se acaba

        # ------------------ BUFFER DE SIGNALS ------------------

        if self.sign_lbl == SIGN_EMPTY:         # no hay signal
            if self.sign_reads != [0, 0, 0, 0]: # recien pasada una signal
                self.counter_no_signal += 1
                if self.counter_no_signal > 3: # evitar que perdidas de signal alteren el comportamiento
                    if (sum(self.sign_reads)) > 10: # minimo de lecturas para evitar lecturas fugaces
                        self.sign_max = int(np.argmax(self.sign_reads)) # signal con mayor conteo
                        self.counter_giro = 0
                        self.girando = False
                        self.counter_stop = 0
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

            # yaw girado desde que EMPEZO el giro (con wrap en +-pi).
            # Antes de girar vale 0, asi no depende de un yaw_prev viejo.
            if self.girando:
                d = self.pose[2] - self.yaw_prev
                self.yaw_post = abs(m.atan2(m.sin(d), m.cos(d)))
            else:
                self.yaw_post = 0.0

            if self.sign_max == SIGN_LEFT:
                if not self.girando:
                    max_vec = self.img2vec(cv_image, "left")
                    self.get_logger().info(f"Max vec  {max_vec}")

                    # exigir varios frames seguidos (evita giros por lecturas fugaces)
                    if max_vec < th:
                        self.counter_giro += 1
                    else:
                        self.counter_giro = 0

                    if self.counter_giro >= n_confirm:
                        self.girando = True
                        self.yaw_prev = self.pose[2]    # yaw medido desde el inicio de la curva

                if self.girando:
                    self.vel_msg.angular.z = 0.35
                    self.vel_msg.linear.x = 0.1
                    self.get_logger().info("Girando izda")
                else: # he detectado la signal pero todavia no le toca girar (hueco signal-curva)
                    self.vel_msg.linear.x = self.road_following_vel.linear.x
                    self.vel_msg.angular.z = self.road_following_vel.angular.z

            elif self.sign_max == SIGN_RIGHT:
                if not self.girando:
                    max_vec = self.img2vec(cv_image, "right")
                    self.get_logger().info(f"Max vec  {max_vec}")

                    if max_vec < th:
                        self.counter_giro += 1
                    else:
                        self.counter_giro = 0

                    if self.counter_giro >= n_confirm:
                        self.girando = True
                        self.yaw_prev = self.pose[2]

                if self.girando:
                    self.vel_msg.angular.z = -0.35
                    self.vel_msg.linear.x = 0.1
                    self.get_logger().info("Girando dere")
                else:
                    self.vel_msg.linear.x = self.road_following_vel.linear.x
                    self.vel_msg.angular.z = self.road_following_vel.angular.z

            elif self.sign_max == SIGN_STOP:
                max_vec = self.img2vec(cv_image, "right")
                if max_vec < th:
                    self.counter_giro += 1
                else:
                    self.counter_giro = 0 
                # usar logica de cuando girar para acercarse mas a la interseccion 

                if self.counter_giro >= n_confirm:
                    self.vel_msg.linear.x = 0.0
                    self.vel_msg.angular.z = 0.0
                    self.counter_stop += 1
                    if self.counter_stop > 50:      # 5 s parado (timer a 10 Hz), luego seguir
                        self.sign_max = 0
                        self.counter_stop = 0
                        # self.vel_msg.angular.z = -0.35
                        # self.vel_msg.linear.x = 0.1 

            else:
                self.vel_msg.linear.x = self.road_following_vel.linear.x
                self.vel_msg.angular.z = self.road_following_vel.angular.z

            # curva completada: reset
            if self.girando and self.yaw_post >= yaw_th:
                self.sign_max = 0
                self.girando = False
                self.counter_giro = 0

        self.get_logger().info(f"Lista de signals: {self.sign_reads} | Max signal: {self.sign_max} | girando: {self.girando}")
        # Publish the final velocity command
        self.vel_pub.publish(self.vel_msg)

    # Helper functions

    def img2vec(self, img, side):

        height, width = img.shape[:2]

        # Eliminar los ultimos 30 pixeles inferiores,
        # igual que en RoadFollowingNode
        img = img[:height-30, :]

        # Analizar unicamente el lateral correspondiente
        if side == "left":
            img = img[:, :45]

        elif side == "right":
            img = img[:, -45:]

        else:
            raise ValueError("side debe ser 'left' o 'right'")

        # Detectar pixeles negros
        mask = (img == 0)

        # FIX: signal tapando la camara -> fila de abajo casi toda negra.
        # Frame no fiable: devolvemos un valor alto para que NO cuente como fin de carretera.
        if mask[-1, :].mean() > 0.8:
            return 999

        # Buscar desde abajo hacia arriba
        rev_mask = mask[::-1, :]

        # Columnas que contienen pixeles negros
        valid = rev_mask.any(axis=0)

        # FIX: sin pixeles negros no es fin de carretera (antes devolvia -1 y disparaba el giro)
        if not np.any(valid):
            return 999

        # Posicion vertical del primer pixel negro
        rows = img.shape[0] - 1 - np.argmax(rev_mask, axis=0)

        # Solo columnas validas (antes los -1 contaminaban la media)
        vec = np.abs(240 - rows[valid])

        # FIX: max, igual que en road_following (antes np.mean)
        return vec.max()

# -------------------------
def main(args=None):
    rclpy.init(args=args)
    node = AutonomousDrivingNode()
    rclpy.spin(node)
    node.destroy_node()
    rclpy.shutdown()

if __name__ == "__main__":
    main()
