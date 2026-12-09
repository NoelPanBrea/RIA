##### RIA

#### Comandos para todo:
python p3_seguir_entrenar.py --calibrar
python p3_seguir_entrenar.py --comprobar
python p3_seguir_entrenar.py --aleatorio --episodios 5
python p3_seguir_entrenar.py --entrenar --algoritmo sac --pasos 10000
python p3_seguir_entrenar.py --evaluar --episodios 5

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
Guía: sin pelota verde, con `detected_object` (readDetectedObject). La caja se redescribe como el blob
(x de -1 a 1; tamaño = 0.6 · ancho_caja / `guia.ancho_ref_frac`, con `ancho_ref_frac` medido con el guía a 0.20 m).
Si el carril no es válido más de `tiempo_max_sin_carril_s` → parada operativa (cmd_vel 0 y fin del episodio).

python p3_seguir_entrenar.py --calibrar --ver --capturas capturas_carril    # guía, IR y carril; ver en directo y guardar
python p3_seguir_entrenar.py --evaluar --configuracion C4 --ver            # registros en logs_P3/evaluacion.csv
python p3_seguir_entrenar.py --evaluar --perfil perfiles/perfil_real.json --ver  # robot real
python p3_seguir_entrenar.py --entrenar --desde mejor_genoma_p3.pkl --poblacion 8 --generaciones 4

--ver: cámara en directo con el carril y el guía recuadrado, máscara debajo (como la cámara de ReSim).
Ventana si hay pantalla; dentro del contenedor, en http://localhost:8080 (publicar el puerto: -p 8080:8080 en start.ps1).

python ReSim.py --manual           # conducir con flechas viendo la cámara (V: geometría <-> detector)
python ReSim.py --entrenar --generaciones 50
python ReSim.py --ver --camara     # ver al mejor con la cámara; --vision usa el detector real

