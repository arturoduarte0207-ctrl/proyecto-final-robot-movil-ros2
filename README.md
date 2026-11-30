# Proyecto Final: Robot Móvil Autónomo con Percepción HÃíbrida (HSV + MLP) en ROS 2

Sistema autónomo en simulación (ROS 2 Lyrical / Gazebo Sim / RViz 2) que detecta, clasifica por color (Verde, Azul, Rojo y Morado) y visita secuencialmente 4 objetivos sin colisiones mediante planificación A*y órbitas perimetrales, Pure Pursuit y una Máquina de Estados Finitos (FSM).

## Requisitos
- Ubuntu 24.04 / ROS 2 Lyrical
- Gazebo Sim (Harmonic) y ros_gz_bridge
- ros2_control (diff_drive_controller, joint_state_broadcaster)
- Python 3, OpenCV (cv_bridge), NumPy

## Compilación
```bash
cd ~/mi_robot_ws
source /opt/ros/lyrical/setup.bash
colcon build --symlink-install
source install/setup.bash
```

## Ejecución (Lanzamiento único)
```bash
ros2 launch mi_robot_bringup sim.launch.py
```

## Estructura de Paquetes
- mi_robot_description: Modelo URDF/Xacro del robot diferencial, mundo celda.sdf, configuraciÃ³n RViz y controladores.
- mi_robot_vision: Nodo color_detector_node con segmentaciÃ³n HSV, clasificador neuronal MLP (3->12->4) y proyecciÃ³n TF2.
- mi_robot_task: Nodo task_navigator_node con FSM, planificador global A(° Ã³rbitas de seguridad y controlador Pure Pursuit.
- mi_robot_bringup: Archivo de lanzamiento maestro (sim.launch.py).
