import rclpy
from rclpy.node import Node
from std_msgs.msg import String
from nav_msgs.msg import Odometry, Path
from geometry_msgs.msg import TwistStamped, PoseStamped, TransformStamped
from visualization_msgs.msg import Marker
from tf2_ros import TransformBroadcaster
import json
import math
import heapq
import time


class EstadoFSM:
    INICIO = 'INICIO'
    DETECTAR = 'DETECTAR'
    PLANIFICAR = 'PLANIFICAR'
    NAVEGAR = 'NAVEGAR'
    LLEGADA = 'LLEGADA'
    RECUPERACION = 'RECUPERACION'
    FIN = 'FIN'


class TaskNavigatorNode(Node):
    def __init__(self):
        super().__init__('task_navigator_node')
        self.sub_obj = self.create_subscription(String, '/detected_objects_json', self.obj_cb, 10)
        self.sub_odom = self.create_subscription(Odometry, '/model/mi_robot/odometry', self.odom_cb, 10)
        self.pub_cmd = self.create_publisher(TwistStamped, '/diff_drive_controller/cmd_vel', 10)
        self.pub_path = self.create_publisher(Path, '/planned_path', 10)
        self.pub_marker = self.create_publisher(Marker, '/fsm_state_marker', 10)
        self.tf_broadcaster = TransformBroadcaster(self)

        self.estado = EstadoFSM.INICIO
        self.robot_x = 0.0
        self.robot_y = 0.0
        self.robot_yaw = 0.0
        self.odom_ready = False
        self.ticks_estables = 0
        self.ticks_estables = 0
        self.ticks_estables = 0

        self.prev_x = None
        self.prev_y = None
        self.distancia_recorrida = 0.0

        self.objetos_detectados = []
        self.objetivos_cola = []
        self.objetivo_actual = None
        self.ruta_actual = []
        self.waypoints_orbita_restantes = 0

        self.tiempo_inicio_mision = None
        self.replanificaciones = 0
        self.colisiones_detectadas = 0
        self.resultados_objetos = []
        self.dist_min_objetivo = float('inf')

        self.ultimo_progreso_t = time.time()
        self.ultimo_progreso_pos = (0.0, 0.0)
        self.reintentos_objetivo = 0
        self.max_reintentos = 3

        self.res = 0.08
        self.min_c = -2.0
        self.max_c = 2.0
        self.grid_size = int((self.max_c - self.min_c) / self.res)

        self.timer = self.create_timer(0.05, self.fsm_step)
        self.get_logger().info(f'[FSM: {self.estado}] Esperando odometria exacta de Gazebo y vision...')

    def cambiar_estado(self, nuevo_estado, motivo=''):
        if self.estado != nuevo_estado:
            msg_extra = f' ({motivo})' if motivo else ''
            self.get_logger().info(f'[FSM] {self.estado} -> {nuevo_estado}{msg_extra}')
            self.estado = nuevo_estado

    def construir_mapa_obstaculos(self):
        ocupados = set()
        for gx in range(self.grid_size):
            for gy in range(self.grid_size):
                wx = self.min_c + (gx + 0.5) * self.res
                wy = self.min_c + (gy + 0.5) * self.res
                # Paredes grises centrales
                if (0.42 - 0.32 <= wx <= 0.42 + 0.32) and (-0.52 <= wy <= 0.52):
                    ocupados.add((gx, gy))
                if (-0.42 - 0.32 <= wx <= -0.42 + 0.32) and (-0.52 <= wy <= 0.52):
                    ocupados.add((gx, gy))
                # Exclusion radial de cubos (0.20 m para permitir orbita limpia de 0.32 m)
                for obj in self.objetos_detectados:
                    if math.hypot(wx - obj['x'], wy - obj['y']) < 0.20:
                        ocupados.add((gx, gy))
        return ocupados

    def mundo_a_grid(self, x, y):
        gx = max(0, min(self.grid_size - 1, int((x - self.min_c) / self.res)))
        gy = max(0, min(self.grid_size - 1, int((y - self.min_c) / self.res)))
        return (gx, gy)

    def grid_a_mundo(self, gx, gy):
        wx = self.min_c + (gx + 0.5) * self.res
        wy = self.min_c + (gy + 0.5) * self.res
        return (wx, wy)

    def celda_libre_cercana(self, celda, obstaculos):
        if celda not in obstaculos:
            return celda
        for r in range(1, 8):
            for dx in range(-r, r + 1):
                for dy in range(-r, r + 1):
                    cand = (celda[0] + dx, celda[1] + dy)
                    if 0 <= cand[0] < self.grid_size and 0 <= cand[1] < self.grid_size:
                        if cand not in obstaculos:
                            return cand
        return celda

    def planificar_astar(self, inicio_w, meta_w):
        obstaculos = self.construir_mapa_obstaculos()
        start = self.celda_libre_cercana(self.mundo_a_grid(*inicio_w), obstaculos)
        goal = self.celda_libre_cercana(self.mundo_a_grid(*meta_w), obstaculos)

        abiertos = [(0, start)]
        vino_de = {}
        costo_g = {start: 0}
        movs = [
            (-1, 0, 1.0), (1, 0, 1.0), (0, -1, 1.0), (0, 1, 1.0),
            (-1, -1, 1.414), (-1, 1, 1.414), (1, -1, 1.414), (1, 1, 1.414)
        ]

        while abiertos:
            _, actual = heapq.heappop(abiertos)
            if actual == goal:
                camino = []
                while actual in vino_de:
                    camino.append(self.grid_a_mundo(*actual))
                    actual = vino_de[actual]
                camino.reverse()
                if len(camino) > 3:
                    camino = camino[::2] + [camino[-1]]
                return camino

            for dx, dy, d_cost in movs:
                vecino = (actual[0] + dx, actual[1] + dy)
                if 0 <= vecino[0] < self.grid_size and 0 <= vecino[1] < self.grid_size:
                    if vecino in obstaculos:
                        continue
                    nuevo_g = costo_g[actual] + d_cost
                    if vecino not in costo_g or nuevo_g < costo_g[vecino]:
                        costo_g[vecino] = nuevo_g
                        h = math.hypot(goal[0] - vecino[0], goal[1] - vecino[1])
                        heapq.heappush(abiertos, (nuevo_g + h, vecino))
                        vino_de[vecino] = actual
        return []

    def generar_orbita_cubo(self, cx, cy, radio=0.32, pasos=16):
        obstaculos = self.construir_mapa_obstaculos()
        ang_base = math.atan2(self.robot_y - cy, self.robot_x - cx)
        # Buscar un angulo inicial libre para entrar limpio a la orbita
        ang_inicio = ang_base
        for offset_idx in range(pasos):
            cand_ang = ang_base + (2.0 * math.pi * offset_idx) / pasos
            tx = max(-1.50, min(1.50, cx + radio * math.cos(cand_ang)))
            ty = max(-1.30, min(1.30, cy + radio * math.sin(cand_ang)))
            if self.mundo_a_grid(tx, ty) not in obstaculos:
                ang_inicio = cand_ang
                break

        puntos_orbita = []
        for i in range(pasos + 1):
            ang = ang_inicio + (2.0 * math.pi * i) / pasos
            px = max(-1.50, min(1.50, cx + radio * math.cos(ang)))
            py = max(-1.30, min(1.30, cy + radio * math.sin(ang)))
            puntos_orbita.append((px, py))
        return puntos_orbita

    def odom_cb(self, msg):
        x = msg.pose.pose.position.x
        y = msg.pose.pose.position.y
        if self.prev_x is not None and self.estado == EstadoFSM.NAVEGAR:
            self.distancia_recorrida += math.hypot(x - self.prev_x, y - self.prev_y)
        self.prev_x = x
        self.prev_y = y

        self.robot_x = x
        self.robot_y = y
        q = msg.pose.pose.orientation
        siny_cosp = 2.0 * (q.w * q.z + q.x * q.y)
        cosy_cosp = 1.0 - 2.0 * (q.y * q.y + q.z * q.z)
        self.robot_yaw = math.atan2(siny_cosp, cosy_cosp)
        self.odom_ready = True

        tf_msg = TransformStamped()
        tf_msg.header.stamp = self.get_clock().now().to_msg()
        tf_msg.header.frame_id = 'odom'
        tf_msg.child_frame_id = 'base_footprint'
        tf_msg.transform.translation.x = float(x)
        tf_msg.transform.translation.y = float(y)
        tf_msg.transform.translation.z = 0.0
        tf_msg.transform.rotation = q
        self.tf_broadcaster.sendTransform(tf_msg)

    def obj_cb(self, msg):
        try:
            datos = json.loads(msg.data)
            if len(datos) >= 3:
                self.objetos_detectados = datos
        except Exception:
            pass

    def publicar_visualizacion_rviz(self):
        ahora = self.get_clock().now().to_msg()

        path_msg = Path()
        path_msg.header.stamp = ahora
        path_msg.header.frame_id = 'odom'
        for wx, wy in self.ruta_actual:
            ps = PoseStamped()
            ps.header = path_msg.header
            ps.pose.position.x = float(wx)
            ps.pose.position.y = float(wy)
            ps.pose.position.z = 0.05
            ps.pose.orientation.w = 1.0
            path_msg.poses.append(ps)
        self.pub_path.publish(path_msg)

        marker = Marker()
        marker.header.stamp = ahora
        marker.header.frame_id = 'base_footprint'
        marker.ns = 'fsm_estado'
        marker.id = 0
        marker.type = Marker.TEXT_VIEW_FACING
        marker.action = Marker.ADD
        marker.pose.position.x = 0.0
        marker.pose.position.y = 0.0
        marker.pose.position.z = 0.35
        marker.scale.z = 0.12
        marker.color.a = 1.0
        marker.color.r = 1.0 if self.estado == EstadoFSM.RECUPERACION else 0.1
        marker.color.g = 0.95 if self.estado != EstadoFSM.RECUPERACION else 0.3
        marker.color.b = 0.2
        obj_txt = f" | Obj: {self.objetivo_actual['color'].upper()}" if self.objetivo_actual else ''
        marker.text = f'FSM: {self.estado}{obj_txt}'
        self.pub_marker.publish(marker)

    def detener_robot(self):
        cmd = TwistStamped()
        cmd.header.stamp = self.get_clock().now().to_msg()
        cmd.header.frame_id = 'base_footprint'
        self.pub_cmd.publish(cmd)

    def imprimir_reporte_final(self):
        duracion = time.time() - self.tiempo_inicio_mision if self.tiempo_inicio_mision else 0.0
        exitosos = sum(1 for r in self.resultados_objetos if r['exito'])
        total = len(self.resultados_objetos)
        tasa = (100.0 * exitosos / total) if total > 0 else 0.0

        self.get_logger().info('==========================================================')
        self.get_logger().info('       REPORTE FINAL DE METRICAS (VARIANTE MOVIL)         ')
        self.get_logger().info('==========================================================')
        self.get_logger().info(f'  * Objetos visitados:       {exitosos}/{total} ({tasa:.1f}% tasa de llegada)')
        self.get_logger().info(f'  * Tiempo total de corrida: {duracion:.2f} s')
        self.get_logger().info(f'  * Longitud trayectoria:    {self.distancia_recorrida:.2f} m')
        self.get_logger().info(f'  * Replanificaciones:       {self.replanificaciones}')
        self.get_logger().info(f'  * Colisiones / atascos:    {self.colisiones_detectadas}')
        for i, r in enumerate(self.resultados_objetos, 1):
            estado_txt = 'OK' if r['exito'] else 'DESCARTADO'
            self.get_logger().info(
                f"    {i}. Cubo {r['color'].upper():5s} -> Dist. min: {r['dist_min']:.3f} m [{estado_txt}]"
            )
        self.get_logger().info('==========================================================')

    def fsm_step(self):
        self.publicar_visualizacion_rviz()

        if self.estado == EstadoFSM.INICIO:
            if self.odom_ready and all(c in [o['color'] for o in self.objetos_detectados] for c in ['verde', 'azul', 'rojo', 'morado']):
                self.tiempo_inicio_mision = time.time()
                prioridad = {'verde': 1, 'azul': 2, 'rojo': 3, 'morado': 4}
                self.objetivos_cola = sorted(
                    self.objetos_detectados,
                    key=lambda d: (
                        prioridad.get(d['color'], 99),
                        math.hypot(d['x'] - self.robot_x, d['y'] - self.robot_y)
                    )
                )
                self.get_logger().info('Secuencia priorizada (Verde -> Azul -> Rojo -> Morado):')
                for i, obj in enumerate(self.objetivos_cola, 1):
                    self.get_logger().info(f"  {i}. {obj['color'].upper()} en ({obj['x']:.2f}, {obj['y']:.2f})")
                self.cambiar_estado(EstadoFSM.DETECTAR, 'Sensores y percepcion listos')

        elif self.estado == EstadoFSM.DETECTAR:
            if not self.objetivos_cola:
                self.detener_robot()
                self.cambiar_estado(EstadoFSM.FIN, 'Cola de objetivos vacia')
                self.imprimir_reporte_final()
                return

            # Reordenar dinámicamente por cercanía dentro del mismo color de mayor prioridad
            prioridad = {'verde': 1, 'azul': 2, 'rojo': 3, 'morado': 4}
            self.objetivos_cola.sort(
                key=lambda d: (
                    prioridad.get(d['color'], 99),
                    math.hypot(d['x'] - self.robot_x, d['y'] - self.robot_y)
                )
            )
            self.objetivo_actual = self.objetivos_cola[0]
            self.reintentos_objetivo = 0
            self.dist_min_objetivo = float('inf')
            self.cambiar_estado(
                EstadoFSM.PLANIFICAR,
                f"Objetivo seleccionado: {self.objetivo_actual['color'].upper()}"
            )

        elif self.estado == EstadoFSM.PLANIFICAR:
            obj = self.objetivo_actual
            orbita = self.generar_orbita_cubo(obj['x'], obj['y'], radio=0.32, pasos=16)
            tramo_astar = self.planificar_astar((self.robot_x, self.robot_y), orbita[0])

            if not tramo_astar:
                tramo_astar = [orbita[0]]

            self.ruta_actual = tramo_astar + orbita
            self.ultimo_progreso_t = time.time()
            self.ultimo_progreso_pos = (self.robot_x, self.robot_y)
            self.cambiar_estado(EstadoFSM.NAVEGAR, f'Ruta secuencial con {len(self.ruta_actual)} waypoints')

        elif self.estado == EstadoFSM.NAVEGAR:
            obj = self.objetivo_actual
            dist_al_cubo = math.hypot(obj['x'] - self.robot_x, obj['y'] - self.robot_y)
            if dist_al_cubo < self.dist_min_objetivo:
                self.dist_min_objetivo = dist_al_cubo

            if math.hypot(self.robot_x - self.ultimo_progreso_pos[0], self.robot_y - self.ultimo_progreso_pos[1]) > 0.05:
                self.ultimo_progreso_pos = (self.robot_x, self.robot_y)
                self.ultimo_progreso_t = time.time()
            elif time.time() - self.ultimo_progreso_t > 7.5:
                self.colisiones_detectadas += 1
                self.detener_robot()
                self.cambiar_estado(EstadoFSM.RECUPERACION, 'Tiempo de avance agotado / posible obstaculo')
                return

            # Consumo estrictamente secuencial de waypoints (1 por 1) para obligar la orbita completa
            wp_x, wp_y = self.ruta_actual[0]
            dx = wp_x - self.robot_x
            dy = wp_y - self.robot_y
            dist = math.hypot(dx, dy)

            if dist < 0.13:
                if len(self.ruta_actual) > 1:
                    self.ruta_actual.pop(0)
                    wp_x, wp_y = self.ruta_actual[0]
                    dx = wp_x - self.robot_x
                    dy = wp_y - self.robot_y
                    dist = math.hypot(dx, dy)
                else:
                    self.detener_robot()
                    self.cambiar_estado(EstadoFSM.LLEGADA, f"Rodeo completo (dist min: {self.dist_min_objetivo:.2f} m)")
                    return

            local_x = math.cos(-self.robot_yaw) * dx - math.sin(-self.robot_yaw) * dy
            local_y = math.sin(-self.robot_yaw) * dx + math.cos(-self.robot_yaw) * dy
            angulo_local = math.atan2(local_y, local_x)

            cmd = TwistStamped()
            cmd.header.stamp = self.get_clock().now().to_msg()
            cmd.header.frame_id = 'base_footprint'

            if abs(angulo_local) > 0.70:
                self.ultimo_progreso_t = time.time()
                cmd.twist.linear.x = 0.0
                cmd.twist.angular.z = 1.25 if angulo_local > 0 else -1.25
            else:
                L_sq = max(0.025, local_x ** 2 + local_y ** 2)
                curvatura = (2.0 * local_y) / L_sq
                v_base = 0.30 if abs(curvatura) < 1.5 else 0.19
                v_lin = v_base * max(0.55, math.cos(angulo_local))
                w_ang = v_lin * curvatura
                cmd.twist.linear.x = v_lin
                cmd.twist.angular.z = max(-1.5, min(1.5, w_ang))

            self.pub_cmd.publish(cmd)

        elif self.estado == EstadoFSM.LLEGADA:
            completado = self.objetivos_cola.pop(0)
            self.resultados_objetos.append({
                'color': completado['color'],
                'dist_min': self.dist_min_objetivo,
                'exito': self.dist_min_objetivo <= 0.50
            })
            self.objetivo_actual = None
            self.ruta_actual = []
            self.cambiar_estado(EstadoFSM.DETECTAR, 'Verificando siguiente objetivo')

        elif self.estado == EstadoFSM.RECUPERACION:
            self.replanificaciones += 1
            self.reintentos_objetivo += 1
            if self.reintentos_objetivo <= self.max_reintentos:
                cmd = TwistStamped()
                cmd.header.stamp = self.get_clock().now().to_msg()
                cmd.header.frame_id = 'base_footprint'
                cmd.twist.linear.x = -0.14
                cmd.twist.angular.z = 0.6
                self.pub_cmd.publish(cmd)
                self.cambiar_estado(EstadoFSM.PLANIFICAR, f'Reintento {self.reintentos_objetivo}/{self.max_reintentos}')
            else:
                fallido = self.objetivos_cola.pop(0)
                self.resultados_objetos.append({
                    'color': fallido['color'],
                    'dist_min': self.dist_min_objetivo,
                    'exito': False
                })
                self.objetivo_actual = None
                self.cambiar_estado(EstadoFSM.DETECTAR, 'Objetivo descartado tras max reintentos')

        elif self.estado == EstadoFSM.FIN:
            pass


def main(args=None):
    rclpy.init(args=args)
    node = TaskNavigatorNode()
    rclpy.spin(node)
    node.destroy_node()
    rclpy.shutdown()


if __name__ == '__main__':
    main()
