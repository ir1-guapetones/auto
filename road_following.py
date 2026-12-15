#!/usr/bin/env python

import rclpy
from rclpy.node import Node
from ament_index_python import get_package_share_directory
from cv_bridge import CvBridge
import cv2
import numpy as np

from sensor_msgs.msg import Image
from geometry_msgs.msg import Twist
from nav_msgs.msg import Odometry
from std_msgs.msg import String, Int32
import json
import math
import time

class RoadFollowingNode(Node):
    def __init__(self):
        super().__init__('road_following_node')
        # Get package path
        self.package_path = get_package_share_directory('road_following')
        # Declare parameters
        self.declare_parameters(
            namespace='',
            parameters=[
                ('ground_image_topic', '/road_perception/ground'), 
                ('cmd_vel_topic', '/cmd_vel'),
                ('odom_topic', '/odom')
            ]
        )

        # Get parameters
        ground_image_topic = self.get_parameter('ground_image_topic').value
        cmd_vel_topic = self.get_parameter('cmd_vel_topic').value
        
        odom_topic = self.get_parameter('odom_topic').value

        # ROS Subscribers
        self.create_subscription(Odometry, odom_topic, self.odom_callback, 10)
        # Ordenes de autonomous_driving: turn_cmd = girar YA (+1 izq, -1 dcha); turn_hint = lado esperado en el proximo cruce
        self.create_subscription(Int32, '/road_following/turn_cmd', self.cmd_callback, 10)
        self.create_subscription(Int32, '/road_following/turn_hint', self.hint_callback, 10)
        ground_image_sub = self.create_subscription(Image, ground_image_topic, self.image_callback, 10)
        
        # ROS Publishers
        self.velocity_publisher = self.create_publisher(Twist, cmd_vel_topic, 10)
        self.debug_publisher = self.create_publisher(String, '/road_following/debug', 10)   # estado interno para el live viewer
        
        # OpenCV bridge
        self.bridge = CvBridge()

        # Behavior variables
        self.yaw = None            # yaw actual (rad) desde odom
        self.yaw_rej = 0
        self.cmd_dir, self.cmd_t = 0, 0.0
        self.hint_dir, self.hint_t = 0, 0.0
        self.turn_end_t = 0.0
        self.turning = False       # estado giro activo
        self.turn_start_yaw = 0.0
        self.wz = 0.0               # velocidad angular medida (odom twist)
        self.wz_stamp = None
        self.odom_ok = False
        self.turn_int = 0.0         # giro acumulado (rad) integrando wz: el yaw de /odom salta entre dos pistas
        self.turn_direction = 1
        self.turn_target = math.radians(70)  # giro objetivo (ajustable)
        # antes era 80
        self.err_f = 0.0
        self.err_prev = 0.0
        self.turn_done = False     # evita reentrar en giro hasta ver recta de nuevo
        
        # Node started message
        self.get_logger().info("Road Following Node started")
        self.get_logger().info('\nLaunch parameters: \n\t> ground_image_topic: %s \n\t> cmd_vel_topic: %s' % (ground_image_topic, cmd_vel_topic))
        
    def cmd_callback(self, msg):
        self.cmd_dir, self.cmd_t = int(msg.data), time.time()

    def hint_callback(self, msg):
        self.hint_dir, self.hint_t = int(msg.data), time.time()

    def odom_callback(self, msg):
        # Giro medido integrando la velocidad angular (twist): no le afectan los saltos de pose entre pistas.
        st = msg.header.stamp.sec + msg.header.stamp.nanosec * 1e-9
        if self.wz_stamp is not None and 0 < st - self.wz_stamp < 0.3:
            if self.turning:
                self.turn_int += abs(msg.twist.twist.angular.z) * (st - self.wz_stamp)
        if self.wz_stamp is None or st > self.wz_stamp:
            self.wz_stamp = st
        self.wz = msg.twist.twist.angular.z
        self.odom_ok = True
        q = msg.pose.pose.orientation
        yaw = math.atan2(2*(q.w*q.z + q.x*q.y), 1 - 2*(q.y*q.y + q.z*q.z))
        # Filtro de continuidad: /odom llega con dos fuentes alternando (yaw -25/-95 grados).
        # Se descartan saltos >15 grados entre mensajes; tras 30 rechazos seguidos se re-engancha.
        if self.yaw is not None:
            d = abs(math.atan2(math.sin(yaw - self.yaw), math.cos(yaw - self.yaw)))
            if d > math.radians(15):
                self.yaw_rej += 1
                if self.yaw_rej < 30:
                    return
        self.yaw_rej = 0
        self.yaw = yaw

    def image_callback(self, msg):
        try:
            # Convert ROS Image message to OpenCV image
            cv_image = self.bridge.imgmsg_to_cv2(msg)
            
            image_width = cv_image.shape[1]
            image_height = cv_image.shape[0]
            
            img = cv_image[:image_height - 30, 15:image_width - 15]

            # Find black pixels
            mask = (img == 0)

            # Reverse rows to search from bottom to top
            rev_mask = mask[::-1, :]

            # Identify columns containing at least one black pixel
            valid = rev_mask.any(axis=0)

            # Find the first black pixel from the bottom in each column
            rows = image_height - 31 - np.argmax(rev_mask, axis=0)

            # Initialize vector with -1 (el nuevo ancho es image_width - 30)
            new_width = img.shape[1]
            vec = np.full(new_width, -1, dtype=int)

            # Calculate values only for valid columns
            vec[valid] = np.abs(240 - rows[valid])

            # Threshold values
            max_vec = vec.max()
            vec[vec <= max_vec - 10] = 0
            
            # TODO: The robot must be in the middle of the road
            th = 120  # antes era 125
            # sim 115
            turned_deg = None
            far_c = None
            if max_vec >= th:
                self.turn_done = False

            now = time.time()
            cmd = self.cmd_dir if now - self.cmd_t < 0.5 else 0
            hint = self.hint_dir if now - self.hint_t < 0.5 else 0
            if not self.turning and self.odom_ok and now - self.turn_end_t > 1.0:
                if cmd != 0:
                    # Giro ORDENADO por autonomous_driving (signal): gira ya, 80 grados por odometria
                    self.turn_direction = cmd
                    self.turn_start_yaw = self.yaw
                    self.turn_int = 0.0
                    self.turn_start_time = now
                    self.turning = True
                elif max_vec < th and not self.turn_done:
                    # Inicio giro propio (fin de carretera). Si hay una signal pendiente manda su lado;
                    # si no, el lado con mas carretera. (Antes ignoraba la signal y podia girar al reves.)
                    if hint != 0:
                        self.turn_direction = hint
                    else:
                        L_side = vec[0:10]
                        R_side = vec[-11:-1]
                        self.turn_direction = 1 if max(L_side) - max(R_side) > 0 else -1
                    self.turn_start_yaw = self.yaw
                    self.turn_int = 0.0
                    self.turn_start_time = now
                    self.turning = True

            if self.turning:
                # ESTADO GIRO: termina por odometria al girar turn_target
                turned = self.turn_int
                turned_deg = round(math.degrees(turned), 1)
                # Timeout de seguridad: si odom no refleja el giro (fuente fantasma) no girar eternamente
                if turned >= self.turn_target or time.time() - self.turn_start_time > 7.0:
                    self.turning = False
                    self.turn_done = True
                    self.turn_end_t = time.time()
                else:
                    angular_velocity = 0.4 * self.turn_direction
                    # El robot tarda 1.5-2.7 s en arrancar la rotacion: hasta que gira de verdad no avanza
                    # (avanzando en ese lag se metia en medio del cruce y rozaba la isla verde).
                    spinning = abs(self.wz) >= 0.25 or time.time() - self.turn_start_time > 2.5
                    linear_velocity = 0.1 if spinning else 0.05

            if self.turning:
                pass
            elif max_vec < th and not self.turn_done:
                # Sin odom aun: giro original
                L_side = vec[0:10]
                R_side = vec[-11:-1]
                direction = 1 if max(L_side) - max(R_side) > 0 else -1
                angular_velocity = 0.4 * direction
                linear_velocity = 0.1
            elif max_vec < th:
                # Giro terminado pero aun sin ver recta: avanza recto
                angular_velocity = 0.0
                linear_velocity = 0.1

            else:
                # ESTADO RECTA: control P suave sobre el centro del fondo de la carretera
                far_idx = np.where(vec >= max_vec - 15)[0]
                far_center = np.median(far_idx)
                far_c = int(far_center)
                # Error normalizado [-1, 1]; positivo = carretera a la izquierda
                err = (new_width / 2 - far_center) / (new_width / 2)

                # Filtro exponencial para quitar ruido frame a frame
                self.err_f = 0.3 * err + 0.7 * self.err_f
                # D sobre error filtrado para amortiguar oscilacion
                d_err = self.err_f - self.err_prev
                self.err_prev = self.err_f

                e = 0.0 if abs(self.err_f) < 0.03 else self.err_f  # zona muerta
                angular_velocity = 0.8 * e + 1.5 * d_err
                linear_velocity = 0.15

            # End TODO
            
            # Publish velocity commands
            twist_msg = Twist()
            twist_msg.linear.x = min(linear_velocity, 0.3)
            twist_msg.angular.z = np.clip(angular_velocity, -0.7, 0.7)
            self.velocity_publisher.publish(twist_msg)
            self.debug_publisher.publish(String(data=json.dumps({
                'mv': int(max_vec), 'th': th, 'turning': self.turning, 'turn_done': self.turn_done,
                'turned': turned_deg, 'dir': self.turn_direction if self.turning else 0,
                'far': far_c, 'err': round(float(self.err_f), 3), 'yaw_rej': self.yaw_rej,
                'lin': round(float(twist_msg.linear.x), 3), 'ang': round(float(twist_msg.angular.z), 3)})))

            # Opencv image show
            cv2.imshow("Road Following", cv_image)
            cv2.waitKey(1)

        except Exception as e:
            self.get_logger().error(f"Failed to process image: {e}")

def main(args=None):
    rclpy.init(args=args)
    road_following_node = RoadFollowingNode()
    try:
        rclpy.spin(road_following_node)
    except KeyboardInterrupt:
        road_following_node.get_logger().info("Node interrupted by keyboard (CTRL+C)")
    finally:
        road_following_node.destroy_node()  
        rclpy.shutdown()

if __name__ == '__main__':
    main()