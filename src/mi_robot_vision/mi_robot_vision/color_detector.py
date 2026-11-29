import rclpy
from rclpy.node import Node
from sensor_msgs.msg import Image, CameraInfo
from geometry_msgs.msg import PoseArray, Pose, TransformStamped
from visualization_msgs.msg import Marker, MarkerArray
from std_msgs.msg import String
from tf2_ros import TransformBroadcaster
from cv_bridge import CvBridge
import cv2
import numpy as np
import json
import time


class ClasificadorColorMLP:
    """Red neuronal MLP ligera entrenada con datos sinteticos de Gazebo (4 clases)."""

    def __init__(self):
        self.clases = ['rojo', 'verde', 'azul', 'morado']
        rng = np.random.default_rng(42)
        X_list, y_list = [], []

        prototipos_bgr = {
            0: np.array([30.0, 30.0, 215.0]),    # Rojo en BGR
            1: np.array([40.0, 205.0, 40.0]),    # Verde en BGR
            2: np.array([210.0, 45.0, 30.0]),    # Azul en BGR
            3: np.array([215.0, 25.0, 165.0]),   # Morado en BGR
        }

        for clase_idx, base in prototipos_bgr.items():
            escalas = rng.uniform(0.55, 1.15, size=(120, 1))
            ruido = rng.normal(0.0, 12.0, size=(120, 3))
            muestras = np.clip(base * escalas + ruido, 0.0, 255.0) / 255.0
            X_list.append(muestras)
            y_list.append(np.full(120, clase_idx, dtype=int))

        X = np.vstack(X_list)
        y = np.concatenate(y_list)
        Y_oh = np.eye(4)[y]

        self.W1 = rng.normal(0.0, 0.5, size=(3, 12))
        self.b1 = np.zeros((1, 12))
        self.W2 = rng.normal(0.0, 0.5, size=(12, 4))
        self.b2 = np.zeros((1, 4))

        lr = 0.15
        for _ in range(350):
            z1 = X @ self.W1 + self.b1
            a1 = np.tanh(z1)
            z2 = a1 @ self.W2 + self.b2
            exp_z = np.exp(z2 - np.max(z2, axis=1, keepdims=True))
            probs = exp_z / np.sum(exp_z, axis=1, keepdims=True)

            dz2 = (probs - Y_oh) / len(X)
            dW2 = a1.T @ dz2
            db2 = np.sum(dz2, axis=0, keepdims=True)
            da1 = dz2 @ self.W2.T
            dz1 = da1 * (1.0 - a1 ** 2)
            dW1 = X.T @ dz1
            db1 = np.sum(dz1, axis=0, keepdims=True)

            self.W2 -= lr * dW2
            self.b2 -= lr * db2
            self.W1 -= lr * dW1
            self.b1 -= lr * db1

    def predecir(self, bgr_tuple):
        x = np.array([[bgr_tuple[0], bgr_tuple[1], bgr_tuple[2]]], dtype=float) / 255.0
        a1 = np.tanh(x @ self.W1 + self.b1)
        z2 = a1 @ self.W2 + self.b2
        exp_z = np.exp(z2 - np.max(z2, axis=1, keepdims=True))
        probs = (exp_z / np.sum(exp_z, axis=1, keepdims=True))[0]
        idx = int(np.argmax(probs))
        return self.clases[idx], float(probs[idx])


class ColorDetectorNode(Node):
    def __init__(self):
        super().__init__('color_detector_node')
        self.bridge = CvBridge()
        self.fx = None
        self.fy = None
        self.cx = None
        self.cy = None
        self.cam_height = 3.45

        self.mlp = ClasificadorColorMLP()
        self.tf_broadcaster = TransformBroadcaster(self)

        # Estadisticas comparativas Clasico (HSV) vs IA (MLP)
        self.frames_procesados = 0
        self.total_detecciones = 0
        self.coincidencias_ia_hsv = 0
        self.tiempo_hsv_ms = 0.0
        self.tiempo_ia_ms = 0.0

        self.sub_info = self.create_subscription(CameraInfo, '/camera/camera_info', self.info_cb, 10)
        self.sub_img = self.create_subscription(Image, '/camera/image_raw', self.img_cb, 10)

        self.pub_poses = self.create_publisher(PoseArray, '/detected_objects', 10)
        self.pub_json = self.create_publisher(String, '/detected_objects_json', 10)
        self.pub_debug = self.create_publisher(Image, '/vision/debug_image', 10)
        self.pub_markers = self.create_publisher(MarkerArray, '/detected_objects_markers', 10)

        self.get_logger().info('Nodo de vision (HSV + IA MLP + TF2) iniciado. Esperando camera_info...')

    def info_cb(self, msg):
        if self.fx is None:
            self.fx = msg.k[0]
            self.cx = msg.k[2]
            self.fy = msg.k[4]
            self.cy = msg.k[5]
            self.get_logger().info(f'Parametros intrinsecos recibidos: fx={self.fx:.1f}, fy={self.fy:.1f}')

    def img_cb(self, msg):
        if self.fx is None:
            return

        ahora = self.get_clock().now().to_msg()
        frame = self.bridge.imgmsg_to_cv2(msg, desired_encoding='bgr8')

        t0_hsv = time.perf_counter()
        hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)

        rangos = {
            'rojo': [
                (np.array([0, 120, 70]), np.array([10, 255, 255])),
                (np.array([170, 120, 70]), np.array([180, 255, 255]))
            ],
            'verde': [
                (np.array([35, 100, 70]), np.array([85, 255, 255]))
            ],
            'azul': [
                (np.array([100, 120, 70]), np.array([128, 255, 255]))
            ],
            'morado': [
                (np.array([129, 60, 50]), np.array([165, 255, 255]))
            ]
        }

        colores_bgr = {'rojo': (0, 0, 255), 'verde': (0, 255, 0), 'azul': (255, 0, 0), 'morado': (215, 25, 165)}
        colores_rgba = {
            'rojo': (0.95, 0.15, 0.15, 0.9),
            'verde': (0.15, 0.90, 0.25, 0.9),
            'azul': (0.15, 0.35, 0.95, 0.9),
            'morado': (0.65, 0.10, 0.85, 0.9)
        }

        pose_array = PoseArray()
        pose_array.header.frame_id = 'odom'
        pose_array.header.stamp = ahora
        marker_array = MarkerArray()
        objetos_detectados = []
        conteo_por_color = {'rojo': 0, 'verde': 0, 'azul': 0, 'morado': 0}

        for color_hsv, intervalos in rangos.items():
            mascara = np.zeros(hsv.shape[:2], dtype=np.uint8)
            for (bajo, alto) in intervalos:
                mascara = cv2.bitwise_or(mascara, cv2.inRange(hsv, bajo, alto))

            kernel = np.ones((5, 5), np.uint8)
            mascara = cv2.morphologyEx(mascara, cv2.MORPH_OPEN, kernel)
            contornos, _ = cv2.findContours(mascara, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

            for cnt in contornos:
                area = cv2.contourArea(cnt)
                if 150 < area < 5000:
                    M = cv2.moments(cnt)
                    if M['m00'] == 0:
                        continue
                    u = int(M['m10'] / M['m00'])
                    v = int(M['m01'] / M['m00'])

                    x_cam = (u - self.cx) * self.cam_height / self.fx
                    y_cam = (v - self.cy) * self.cam_height / self.fy
                    x_mundo = -y_cam
                    y_mundo = -x_cam

                    # Clasificacion paralela mediante Red Neuronal MLP (IA-2)
                    t0_ia = time.perf_counter()
                    mask_obj = np.zeros(frame.shape[:2], dtype=np.uint8)
                    cv2.drawContours(mask_obj, [cnt], -1, 255, -1)
                    bgr_mean = np.array(cv2.mean(frame, mask=mask_obj)[:3])
                    color_ia, conf_ia = self.mlp.predecir(bgr_mean)
                    self.tiempo_ia_ms += (time.perf_counter() - t0_ia) * 1000.0

                    self.total_detecciones += 1
                    if color_ia == color_hsv:
                        self.coincidencias_ia_hsv += 1

                    conteo_por_color[color_hsv] += 1
                    frame_hijo = f"cubo_{color_hsv}_{conteo_por_color[color_hsv]}"

                    # Publicacion en arbol TF2 (RF3)
                    tf_msg = TransformStamped()
                    tf_msg.header.stamp = ahora
                    tf_msg.header.frame_id = 'odom'
                    tf_msg.child_frame_id = frame_hijo
                    tf_msg.transform.translation.x = float(x_mundo)
                    tf_msg.transform.translation.y = float(y_mundo)
                    tf_msg.transform.translation.z = 0.05
                    tf_msg.transform.rotation.w = 1.0
                    self.tf_broadcaster.sendTransform(tf_msg)

                    p = Pose()
                    p.position.x = float(x_mundo)
                    p.position.y = float(y_mundo)
                    p.position.z = 0.05
                    p.orientation.w = 1.0
                    pose_array.poses.append(p)

                    # Marcador 3D para RViz 2 (RF7)
                    mk = Marker()
                    mk.header.stamp = ahora
                    mk.header.frame_id = 'odom'
                    mk.ns = 'objetos_detectados'
                    mk.id = len(objetos_detectados)
                    mk.type = Marker.CUBE
                    mk.action = Marker.ADD
                    mk.pose = p
                    mk.scale.x = 0.12
                    mk.scale.y = 0.12
                    mk.scale.z = 0.12
                    r_c, g_c, b_c, a_c = colores_rgba[color_hsv]
                    mk.color.r, mk.color.g, mk.color.b, mk.color.a = r_c, g_c, b_c, a_c
                    marker_array.markers.append(mk)

                    objetos_detectados.append({
                        'color': color_hsv,
                        'color_ia': color_ia,
                        'conf_ia': round(conf_ia, 3),
                        'frame_tf': frame_hijo,
                        'x': round(float(x_mundo), 3),
                        'y': round(float(y_mundo), 3)
                    })

                    x, y, w, h = cv2.boundingRect(cnt)
                    cv2.rectangle(frame, (x, y), (x + w, y + h), colores_bgr[color_hsv], 2)
                    texto = f"HSV:{color_hsv} | IA:{color_ia}({conf_ia*100:.0f}%) [{x_mundo:.2f},{y_mundo:.2f}]"
                    cv2.putText(frame, texto, (x, y - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.42, colores_bgr[color_hsv], 2)

        self.tiempo_hsv_ms += (time.perf_counter() - t0_hsv) * 1000.0
        self.frames_procesados += 1

        if self.frames_procesados % 60 == 0 and self.total_detecciones > 0:
            acc = 100.0 * self.coincidencias_ia_hsv / self.total_detecciones
            t_hsv_avg = self.tiempo_hsv_ms / self.frames_procesados
            t_ia_avg = self.tiempo_ia_ms / self.total_detecciones
            self.get_logger().info(
                f"[Comparativa CV vs IA] Concordancia MLP/HSV: {acc:.1f}% | "
                f"Tiempo HSV: {t_hsv_avg:.2f} ms/img | Tiempo MLP: {t_ia_avg:.3f} ms/obj"
            )

        self.pub_poses.publish(pose_array)
        self.pub_markers.publish(marker_array)
        msg_json = String()
        msg_json.data = json.dumps(objetos_detectados)
        self.pub_json.publish(msg_json)
        self.pub_debug.publish(self.bridge.cv2_to_imgmsg(frame, encoding='bgr8'))


def main(args=None):
    rclpy.init(args=args)
    node = ColorDetectorNode()
    rclpy.spin(node)
    node.destroy_node()
    rclpy.shutdown()


if __name__ == '__main__':
    main()
