from p2_seguir_env import RoboboSeguirEnv
from p3_comun import cargar_perfil
import math


env = RoboboSeguirEnv(cargar_perfil('perfiles/perfil_sim.json'))
import numpy as np
obs, _ = env.reset()
for i in range(6):
    obs, r, t, tr, info = env.step(np.array([-1.0, 1.0]))   # parado, giro máximo a la izquierda
    # print(i, 'x =', round(info['x'], 3))
    print(i, 'ang =', math.degrees(math.atan(info['x'] * math.tan(math.radians(60) / 2))))
