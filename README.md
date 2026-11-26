##### RIA

#### Comandos para todo:
python p2_seguir_entrenar.py --calibrar
python p2_seguir_entrenar.py --comprobar
python p2_seguir_entrenar.py --aleatorio --episodios 5
python p2_seguir_entrenar.py --entrenar --algoritmo sac --pasos 10000
python p2_seguir_entrenar.py --evaluar --episodios 5

### Cargar el contenedor desde (cmd):
cd ..\..\..
powershell -ExecutionPolicy Bypass -File start.ps1
powershell -ExecutionPolicy Bypass -File terminal.ps1

### Ejecutar los módulos principales:
ros2 run robobo_ros2 robobo_container --ros-args -p ip:=host.docker.internal
ros2 run robobo_ros2 robobo_container --ros-args -p ip:=host.docker.internal -p modules:="['blob', 'sim']"


### Actualizar el contenedor:
cd ..\..\..
powershell -ExecutionPolicy Bypass -File build.ps1 --robobo
powershell -ExecutionPolicy Bypass -File build.ps1 --pip
powershell -ExecutionPolicy Bypass -File build.ps1 --all

## ReSim
python ReSim.py --pista                        # 1º: comprobar el camino del guía
python ReSim.py --entrenar --generaciones 50   # entrenar sin ventana (rápido)
python ReSim.py --entrenar --mostrar-cada 5    # ver al mejor cada 5 generaciones
python ReSim.py --ver                          # ver el mejor genoma guardado

## P3 — Carril
Ficheros nuevos: `percepcion_carril.py` (detector OpenCV, basado en SeguirCarril de FRI),
`p3_comun.py` (perfil, observación y recompensa del carril), `camara_virtual.py` (cámara de ReSim),
`perfiles/perfil_sim.json`, `perfiles/perfil_real.json` (unidades en el sufijo de cada clave), `config_p3.txt` (11 entradas).

Observación: las 7 de la P2 + desplazamiento, ángulo, validez y tiempo sin carril.
Si el carril no es válido más de `tiempo_max_sin_carril_s` → parada operativa (cmd_vel 0 y fin del episodio).

python p2_seguir_entrenar.py --calibrar --capturas capturas_carril          # blob, IR y carril; guarda la detección
python p2_seguir_entrenar.py --evaluar --configuracion C4                  # registros en logs_P3/evaluacion.csv
python p2_seguir_entrenar.py --evaluar --perfil perfiles/perfil_real.json  # robot real
python p2_seguir_entrenar.py --entrenar --desde mejor_genoma_p3.pkl --poblacion 8 --generaciones 4

python ReSim.py --manual           # conducir con flechas viendo la cámara (V: geometría <-> detector)
python ReSim.py --entrenar --generaciones 50
python ReSim.py --ver --camara     # ver al mejor con la cámara; --vision usa el detector real

