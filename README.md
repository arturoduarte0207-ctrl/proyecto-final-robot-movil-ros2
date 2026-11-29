# Sistema Autonomo de Percepcion, Planificacion y Navegacion en ROS 2

Proyecto Final de Programacion de Robots (Universidad de Guadalajara - Mecatronica Inteligente).
Variante para robot movil de traccion diferencial en Gazebo Sim y ROS 2 con percepcion hibrida (HSV + red neuronal MLP), TF2, planificacion A* con Pure Pursuit y Maquina de Estados Finitos (FSM) con recuperacion ante fallas.

## Estructura de Paquetes
- mi_robot_description: Modelo URDF/Xacro, mundo celda.sdf, controladores y perfil RViz 2
- mi_robot_vision: Nodo de percepcion (segmentacion HSV + clasificador neuronal MLP + TF2)
- mi_robot_task: Maquina de Estados Finitos (FSM), planificador A* y controlador Pure Pursuit
- mi_robot_bringup: Archivo maestro sim.launch.py para ejecucion unificada

## Compilacion y Ejecucion Unificada
colcon build
source install/setup.bash
ros2 launch mi_robot_bringup sim.launch.py
