#!/usr/bin/env python3
import rclpy
from rclpy.node import Node

import numpy as np
import math as m
from cv_bridge import CvBridge
import json, time

from std_msgs.msg import Int32, String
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
        self.odom_topic = odom_topic
        scan_topic_ = self.get_parameter('scan_topic').value
        self.lidar_type = self.get_parameter('lidar_type').value
        self.simulation = self.get_parameter('simulation').get_parameter_value().bool_value

        # Variables for callbacks
        self.pose = [0, 0, 0]  # x, y, yaw
        self.act_ticks = 0
        self.dist_dr, self.dist_odom, self.t_tick, self.trig_count = 0.0, 0.0, None, 0
        self.odom_ok = False
        self.odom_rej = 0
        self.front_scan = []
        self.scan_uninitialized = True
        self.sign_lbl = SIGN_EMPTY

        self.road_following_vel = Twist()
        self.vel_msg = Twist()

        # Used for image processing
        self.bridge = CvBridge()

        # Estado del automata
        self.state = 0
        self.trigger = False
    
        # Variables para las signals
        self.sign_reads = [0, 0, 0, 0]
        self.sign_max = 0
        self.no_sign_counts = 0

        # Medir desplazamiento
        self.pos_prev = None
        self.pos_post = None

        # Medir giro
        self.yaw_prev = None
        self.yaw_post = None

        # Contar tiempo en el stop
        self.stop = 0

        # Espacio libre (estilo road_following) en cada lado de la imagen ground
        # Puntos (columnas, alturas) del primer pixel negro en las columnas extremas de cada lado
        self.points_left = (np.array([]), np.array([]))
        self.points_right = (np.array([]), np.array([]))

        self.road_far = 240

        # Subscribers
        # Estado del giro de road_following (turning/turned): coordinacion de giros
        self.create_subscription(String, '/road_following/debug', self.rf_debug_callback, 10)
        self.rf_debug = {}
        self.rf_turn_seen = False
        self.approach_ticks = 12   # ticks (0.1 s) de avance recto tras el trigger antes de ordenar el giro
        self.pending_reads = [0, 0, 0, 0]   # signals vistas en la 2a mitad de un giro (la siguiente suele aparecer antes de acabarlo)
        self.turn_cmd_pub = self.create_publisher(Int32, '/road_following/turn_cmd', 10)
        self.turn_hint_pub = self.create_publisher(Int32, '/road_following/turn_hint', 10)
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
        x, y = msg.pose.pose.position.x, msg.pose.pose.position.y

        # Filtro de continuidad: /odom llegaba con DOS fuentes alternando (yaw -25/-95 grados, saltos de
        # 0.4 m). Se bloquea en una y se descartan saltos >15 grados o >0.1 m entre mensajes. Si 30 seguidos
        # son rechazados (se perdio la fuente buena / reset de odom), se re-engancha.
        if self.odom_ok:
            dyaw = abs(m.atan2(m.sin(yaw - self.pose[2]), m.cos(yaw - self.pose[2])))
            dpos = m.hypot(x - self.pose[0], y - self.pose[1])
            if dyaw > m.radians(15) or dpos > 0.1:
                self.odom_rej += 1
                if self.odom_rej < 30:
                    return
        self.odom_rej = 0
        self.odom_ok = True
        self.pose[0] = x
        self.pose[1] = y
        self.pose[2] = yaw
        #self.get_logger().info(f"Odom Pose -> X: {self.pose[0]:.2f}, Y: {self.pose[1]:.2f}, Yaw: {m.degrees(self.pose[2]):.2f} deg")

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
            #self.get_logger().info(f"Lidar Front Scan Length: {len(self.front_scan)}")


    def traffic_signs_callback(self, msg):

        # Get the signal with the largest BBox 
        if msg.signs:
            max_sign = max(msg.signs, key=lambda s: s.bbox.size_x * s.bbox.size_y)
            self.sign_lbl = int(max_sign.class_num)
        else:
            self.sign_lbl = SIGN_EMPTY

        # Print detected sign label for debugging, remove later
        #self.get_logger().info(f"Detected Traffic Sign Label: {self.sign_lbl}")


    def ground_image_callback(self, msg):
        
        # Convert ROS Image message to OpenCV image
        cv_image = self.bridge.imgmsg_to_cv2(msg)
        image_width = cv_image.shape[1]
        image_height = cv_image.shape[0]
        # Print image information, remove later
        #self.get_logger().info(f"Image width (columns): {image_width}, Image height (rows): {image_height}")
        # Print pixel info, remove later
        #self.get_logger().info(f"Pixel info: {cv_image[image_width//2, image_height//2]}")


        # Altura del fondo de la carretera: MISMO calculo que road_following (max_vec). Cuando baja de ~125
        # road_following empieza a girar por si mismo: es el cruce. Las signals (giro/stop) actuan en ese punto.
        img = cv_image[:image_height - 30, 15:image_width - 15]
        rev_mask = (img == 0)[::-1, :]
        valid = rev_mask.any(axis=0)
        rows = image_height - 31 - np.argmax(rev_mask, axis=0)
        vec = np.where(valid, np.abs(240 - rows), 240)   # columna sin negro = carretera hasta el borde superior (lejos)
        self.road_far = int(vec.max())
        self.last_roi = (image_width, image_height)

        # Espacio libre en cada lado: misma idea que road_following, sobre ROI pequeña
        bottom = 30                      # filas ignoradas abajo (como road_following)
        side_w = image_width // 8        # ancho ROI lateral (estrecho: en el cruce se ve muy poco pasillo)
        margin = 5
        left_roi = cv_image[:image_height - bottom, margin:side_w]
        right_roi = cv_image[:image_height - bottom, image_width - side_w:image_width - margin]
        self.points_left = self.free_space(left_roi, bottom)
        self.points_right = self.free_space(right_roi, bottom)

    def rf_debug_callback(self, msg):
        try: self.rf_debug = json.loads(msg.data)
        except Exception: pass

    def free_space(self, roi, bottom):
        """Distancia (px, desde borde inferior de la imagen) hasta el primer pixel negro
        subiendo por cada columna del ROI. Devuelve (columnas, distancias) solo de las
        columnas en las que se ve un borde, para ajustar la regresion lineal."""
        rev_mask = (roi == 0)[::-1, :]
        has_black = rev_mask.any(axis=0)
        first_black = np.argmax(rev_mask, axis=0)
        dist = first_black + bottom + 1
        # columna sin negro: libre entero (no hay borde que ajustar, se descarta)
        # columna negra ya en la primera fila: estamos fuera de la carretera, se descarta
        # (si no, daria una recta plana y muy baja = falso positivo)
        valid = has_black & (first_black > 0)
        return np.flatnonzero(valid), dist[valid]

    def follow_road_callback(self, msg):
        self.road_following_vel = msg
        # Print received velocity for debugging, remove later
        #self.get_logger().info(f"Received Road Following Velocity -> Linear: {msg.linear.x:.2f}, Angular: {msg.angular.z:.2f}")

    def subsumption_architecture(self):
        # ------------------ PARAMS  ------------------
        n_th = 10   # Num de SIGN_EMPTY para decidir cuando he dejado de ver una signal
        dist_th = 0.2 # Num en metros de dif entre dejar de ver signal y action take moment
        turn_th = 0.7 # Num en rads de dif entre empezar un giro y terminar un giro
        slope_th = 0.15 # Pendiente maxima de la recta plana del cruce (en cualquiera de los dos ROI)
        slope_tilt_th = 0.5 # Pendiente maxima si el robot va girado y la recta llega inclinada (-0.36..-0.6 medido)
        tilt_min_dist = 0.45 # m recorridos en estado 2 antes de aceptar una recta inclinada (antes disparaba lejos: borde diagonal, no cruce)
        height_th = 136 # Altura (px) de la recta por debajo de la cual el cruce esta cerca (sesion 1: disparos correctos en 134-136)
        error_th = 8 # Error maximo (px) del ajuste: descarta puntos que no forman una recta
        end_th = 125 # Fondo de carretera (px) por debajo del cual la carretera se acaba: mismo umbral con el que road_following gira solo
        confirm_n = 2 # Ticks seguidos cumpliendo la condicion antes de actuar (descarta ruido)
        min_points = 5 # Num minimo de puntos para fiarse de la regresion (hay pocos en el cruce)
        dist_max = 1.0 # Seguridad: si se recorre esto (m, integrando la velocidad ordenada) sin ver el cruce, se salta la signal


        # ------------------ ESTADOS ------------------
        # Estado 0: Recta no signal
        # ↓ Read 1 signal
        # Estado 1: Read signals and save in reads
        # ↓ No signals durante x ticks
        # Estado 2: When 2 turn with odom
        # ↓ Toca realziar action
        # Estado 3: Haciendo actions
        # ↓ Finish action with odom
        # Estado 0
        
        turn_cmd = 0   # +1 izq / -1 dcha: orden de giro a road_following (solo en estado 3)

        # ------------------ Estado 0 ------------------
        if self.state == 0:
            # Manda road_following
            self.vel_msg.linear.x = self.road_following_vel.linear.x
            self.vel_msg.angular.z = self.road_following_vel.angular.z
            self.get_logger().info(f"Estado {self.state}")


            # Trigger de cambio de estado
            if self.sign_lbl != SIGN_EMPTY:
                self.state = 1
                self.get_logger().info(f"Cambio a estado {self.state}")

        # ------------------ Estado 1 ------------------
        if self.state == 1:
            # Manda road_following
            self.vel_msg.linear.x = self.road_following_vel.linear.x * 0.8
            self.vel_msg.angular.z = self.road_following_vel.angular.z
            self.get_logger().info(f"Estado {self.state}")

            # Si no pongo esto, guardaria las SIGN_EMPTY y el max podria dar SIGN_EMPTY
            if self.sign_lbl != SIGN_EMPTY:
                self.sign_reads[self.sign_lbl] += 1
                self.no_sign_counts = 0
            # Guardo el num de SIGN_EMPTY seguidas para el trigger
            else:
                self.no_sign_counts += 1

            # Trigger de cambio de estado
            if self.no_sign_counts > n_th:
                self.state = 2
                self.get_logger().info(f"Cambio a estado {self.state}")
                self.dist_dr, self.dist_odom, self.t_tick, self.trig_count = 0.0, 0.0, None, 0
                # Guardo action a realizar
                self.sign_max = int(np.argmax(self.sign_reads))
                # Reset de reads
                self.sign_reads = [0, 0, 0, 0]
                self.no_sign_counts = 0
        
        # ------------------ Estado 2 ------------------
        if self.state == 2:
            # Manda road_following
            self.vel_msg.linear.x = self.road_following_vel.linear.x * 0.8
            self.vel_msg.angular.z = self.road_following_vel.angular.z
            self.get_logger().info(f"Estado {self.state}")
            
            
            # Guardo pos initial solo una vez
            if self.pos_prev == None: self.pos_prev = self.pose[0], self.pose[1]
            
            # Guardo pos del robot en cada momento
            self.pos_post = self.pose[0], self.pose[1]

            # Distancia en estado 2: se integra la velocidad ORDENADA (/odom daba saltos de 0.85 m al re-engancharse
            # el filtro y forzaba el dist_max). La de odom queda solo como diagnostico en el meta.
            now_t = time.time()
            if self.t_tick is not None:
                self.dist_dr += max(float(self.vel_msg.linear.x), 0.0) * min(now_t - self.t_tick, 0.3)
            self.t_tick = now_t
            dist = self.dist_dr
            self.dist_odom = abs(m.sqrt((self.pos_prev[0] - self.pos_post[0])**2 + (self.pos_prev[1] - self.pos_post[1])**2))

            # Trigger (giros Y stop, misma logica y misma distancia). Se actua cuando:
            #  a) recta PLANA cercana en cualquier ROI (|pendiente|<slope_th, h<height_th): boca del cruce, o
            #  b) recta INCLINADA (robot girado) en el ROI del giro, solo tras tilt_min_dist recorridos, o
            #  c) el fondo de la carretera baja de end_th (la carretera se acaba: road_following giraria solo).
            if self.sign_max in (SIGN_LEFT, SIGN_RIGHT, SIGN_STOP):
                turn_side = "izq" if self.sign_max == SIGN_LEFT else "der"
                flat = tilted = False
                for name, (cols, heights) in (("izq", self.points_left), ("der", self.points_right)):
                    if len(cols) >= min_points:
                        slope, intercept = np.polyfit(cols, heights, 1)
                        height = float(np.mean(heights))
                        error = float(np.std(heights - (slope * cols + intercept)))
                        if height < height_th and error < error_th:
                            if abs(slope) < slope_th:
                                flat = True
                            elif abs(slope) < slope_tilt_th and name == turn_side and dist > tilt_min_dist:
                                tilted = True
                end = self.road_far < end_th
                why = "plana" if flat else "inclinada" if tilted else "fin_carretera" if end else ""
                self.trig_count = self.trig_count + 1 if (flat or tilted or end) else 0
                take_action = self.trig_count >= confirm_n
                if take_action:
                    self.get_logger().info(f"Trigger ({why}): dist {dist:.2f}, fondo {self.road_far}")
                if dist > dist_max:
                    self.sign_max = SIGN_FORWARD
                    # esto hace que si se pasa la signal sin actuar, continue con road_following
                    # como tal pasa a SIGN_FORWARD -> estado 3 -> estado 0

            else: # SIGN_FORWARD
                take_action = dist > dist_th


                
            # Trigger de cambio de estado
            if take_action:
                self.state = 3
                self.get_logger().info(f"Cambio a estado {self.state}")
                # Reset variables
                self.pos_prev= None
                self.pos_post = None



        # ------------------ Estado 3 ------------------
        if self.state == 3:
            # Manda Action
            finish_turn = False
            if self.sign_max in (SIGN_LEFT, SIGN_RIGHT):
                # El giro lo hace UN solo nodo: road_following (80 grados por odometria, mismo giro que va bien).
                # Antes giraban los dos: ~40 grados aqui + 80 alli (sobregiro) o incluso en sentidos opuestos.
                direction = 1 if self.sign_max == SIGN_LEFT else -1
                rf_turning = bool(self.rf_debug.get('turning'))
                if rf_turning: self.rf_turn_seen = True
                # La siguiente signal puede verse antes de que acabe el giro (vuelta 2: izq a t=91.4 con el giro hasta 93.7).
                # Pasada la mitad del giro la signal anterior ya no esta a la vista, asi que se acumula para despues.
                turned_now = self.rf_debug.get('turned')
                if self.sign_lbl != SIGN_EMPTY and turned_now is not None and turned_now >= 45:
                    self.pending_reads[int(self.sign_lbl)] += 1
                self.act_ticks += 1
                # Se manda la orden hasta que road_following confirma que esta girando
                # Primero avanza APPROACH_TICKS en recto (posicion de giro fija); luego road_following gira en sitio hasta que
                # el robot arranca la rotacion (tarda 1.5-2.7 s en llegar a 0.4 rad/s) y sigue con el arco.
                approaching = self.act_ticks <= self.approach_ticks
                turn_cmd = 0 if (self.rf_turn_seen or approaching) else direction
                self.vel_msg.linear.x = self.road_following_vel.linear.x
                self.vel_msg.angular.z = self.road_following_vel.angular.z
                self.get_logger().info(f"Giro {'izda' if direction > 0 else 'dcha'} (road_following: girando={rf_turning}, girado={self.rf_debug.get('turned')})")
                if self.rf_turn_seen and not rf_turning:
                    finish_turn = True                       # road_following ya termino sus 80 grados
                elif self.act_ticks > 100:
                    finish_turn = True
                    self.get_logger().warn("Timeout del giro (10 s)")
                elif not self.rf_turn_seen and self.act_ticks > self.approach_ticks + 15:
                    finish_turn = True
                    self.get_logger().warn("road_following no respondio a la orden de giro (1.5 s)")

            if self.sign_max == SIGN_STOP:
                # Hacer stop
                self.vel_msg.angular.z = 0.0
                self.vel_msg.linear.x = 0.0
                self.get_logger().info("Stop")

                # Contar duracion de stop
                self.stop += 1
                if self.stop > 50:
                    # Despues de stop, girar dere
                    self.sign_max = SIGN_RIGHT
                    self.get_logger().info("Salgo del stop")
                    # Reset counter stop
                    self.stop = 0

            if self.sign_max == SIGN_FORWARD:
                self.state = 0
                self.get_logger().info(f"Cambio a estado {self.state}")
                self.yaw_prev = None
                self.yaw_post = None

            if finish_turn:
                self.state = 0
                self.act_ticks = 0
                self.rf_turn_seen = False
                turn_cmd = 0
                if sum(self.pending_reads) >= 2:
                    # Habia una signal ya a la vista antes de acabar el giro: seguir directamente en estado 1
                    self.sign_reads = list(self.pending_reads)
                    self.no_sign_counts = 0
                    self.state = 1
                    self.get_logger().info(f"Signal vista durante el giro {self.pending_reads}: estado 1")
                self.pending_reads = [0, 0, 0, 0]
                self.get_logger().info(f"Cambio a estado {self.state}")

        # Ordenes a road_following: direccion esperada en el cruce (hint) y giro ya (cmd)
        hint = 0
        if self.state in (2, 3):
            hint = 1 if self.sign_max == SIGN_LEFT else -1 if self.sign_max in (SIGN_RIGHT, SIGN_STOP) else 0
        self.turn_hint_pub.publish(Int32(data=int(hint)))
        self.turn_cmd_pub.publish(Int32(data=int(turn_cmd)))

        # Publish the final velocity command
        self.vel_pub.publish(self.vel_msg)

# -------------------------
def main(args=None):
    rclpy.init(args=args)
    node = AutonomousDrivingNode()
    rclpy.spin(node)
    node.destroy_node()
    rclpy.shutdown()

if __name__ == "__main__":
    main()