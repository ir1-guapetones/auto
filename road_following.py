#!/usr/bin/env python

import rclpy
from rclpy.node import Node
from ament_index_python import get_package_share_directory
from cv_bridge import CvBridge
import cv2
import numpy as np

from sensor_msgs.msg import Image
from geometry_msgs.msg import Twist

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
                ('cmd_vel_topic', '/cmd_vel')
            ]
        )

        # Get parameters
        ground_image_topic = self.get_parameter('ground_image_topic').value
        cmd_vel_topic = self.get_parameter('cmd_vel_topic').value
        
        # ROS Subscribers
        ground_image_sub = self.create_subscription(Image, ground_image_topic, self.image_callback, 10)
        
        # ROS Publishers
        self.velocity_publisher = self.create_publisher(Twist, cmd_vel_topic, 10)
        
        # OpenCV bridge
        self.bridge = CvBridge()

        # Behavior variables

        
        # Node started message
        self.get_logger().info("Road Following Node started")
        self.get_logger().info('\nLaunch parameters: \n\t> ground_image_topic: %s \n\t> cmd_vel_topic: %s' % (ground_image_topic, cmd_vel_topic))
        
    # def image2vec(self, cv_image):
    #     try:
    #         image_width = cv_image.shape[1]
    #         image_height = cv_image.shape[0]
    #         vec = []
    #         for col in range(image_width):
    #             vec.append(-1)
    #             for row in reversed(range(image_height-20)):
    #                 if vec[col]==-1:
    #                     if cv_image[row,col]==0:
    #                         vec[col]=row
    #         print(vec)
    #         return(vec)
    #     except Exception as e:
    #         self.get_logger().error(f"Failed to process image: {e}")



    def image_callback(self, msg):
        try:
            # Convert ROS Image message to OpenCV image
            cv_image = self.bridge.imgmsg_to_cv2(msg)
            # vec = image2vec(self, cv_image) 

            image_width = cv_image.shape[1]
            image_height = cv_image.shape[0]
            #vec = []
            # for col in range(image_width):
            #     vec.append(-1)
            #     for row in reversed(range(image_height-30)):
            #         if vec[col]==-1:
            #             if cv_image[row,col]==0:
            #                 vec[col]=abs(240-row)
            # # print(vec)
            # max_vec = max(vec)
            # # print(type(max_vec))
            # for i in range(len(vec)):
            #     if vec[i] <= max_vec-10:
            #         vec[i] = 0

            # print(vec)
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
            
            # image_width = cv_image.shape[1]
            # image_height = cv_image.shape[0]
            # Print image information
            # self.get_logger().info(f"Image width (columns): {image_width}, Image height (rows): {image_height}")
            # Pixel info
            # self.get_logger().info(f"Pixel info: {cv_image[image_height//2, image_width//2]}")
            
            # TODO: The robot must be in the middle of the road
            th = 125
            if max_vec<th:
                L_side = vec[0:10]
                R_side = vec[-11:-1]
                direction = 1 if max(L_side) - max(R_side) > 0 else -1
                print(f"estado giro")
                angular_velocity = 0.35 * direction
                linear_velocity = 0.1

            else:
                # --- 1. Lógica de dirección original ---
                max_point = np.argmax(vec)
                mid_points = np.average(vec[new_width//2-10:new_width//2+10])
                dir = 1 if new_width//2 - max_point > 0 else -1
                turn = abs(mid_points-vec[max_point])*dir
                direction_error = turn / new_width

                # --- 2. Nueva lógica de posición (segmento del fondo) ---
                # Agrupamos los puntos que están más lejos (el fondo de la carretera)
                far_threshold = max_vec - 15  # Margen para considerar que están "al fondo"
                far_indices = np.where(vec >= far_threshold)[0]
                
                if len(far_indices) > 0:
                    # Calculamos el centro X del fondo
                    far_center = np.mean(far_indices)
                    # Error positivo si el fondo está a la izquierda, negativo si a la derecha
                    position_error = (new_width // 2) - far_center
                else:
                    position_error = 0.0

                # --- 3. Combinar ambos controles ---
                # k_pos: Cuánto corrige su posición lateral
                # k_dir: Cuánto corrige su ángulo de dirección
                k_pos = 0.001  # Tendrás que calibrar este valor
                k_dir = 1.0    # Mantenemos tu lógica de dirección
                
                angular_velocity = ((k_pos * position_error) + (k_dir * direction_error)) * 0.9
                linear_velocity = 0.15
                
                # print(f"Pos Error: {position_error:.2f}, Dir Error: {direction_error:.2f}")


            


            # End TODO
            
            # Publish velocity commands
            twist_msg = Twist()
            twist_msg.linear.x = min(linear_velocity, 0.3)
            twist_msg.angular.z = np.clip(angular_velocity, -0.7, 0.7)
            self.velocity_publisher.publish(twist_msg)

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
