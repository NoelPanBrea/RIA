"""
Practica 3 - Lo comun al entorno ROS (p2_seguir_env.py) y a ReSim.py:
perfil externo, observacion del carril y recompensa del carril.

Observacion (11): las 7 de la P2 en el mismo orden (asi un genoma de la
P2 sirve de semilla con --desde) + 4 del carril:
  7 desplazamiento  8 angulo  9 validez  10 tiempo sin carril valido
Si el carril no es valido se mantienen el ultimo desplazamiento y angulo
validos (como con el blob del guia).
"""

import json

N_OBS = 11
OBS_BAJO = [-1, 0, 0, 0, 0, -1, -1, -1, -1, 0, 0]
OBS_ALTO = [1] * N_OBS

K_CARRIL = 1.2        # premio por ir centrado en el carril
K_SIN_CARRIL = 0.3    # castigo por paso sin carril valido
K_SALIDA = 2.0        # castigo por paso fuera del carril
R_PARADA = 10.0       # castigo por parada operativa


def cargar_perfil(ruta):
    with open(ruta, encoding='utf-8') as f:
        return json.load(f)


class MemoriaCarril:
    def __init__(self, t_max):
        self.t_max = t_max
        self.reiniciar(0.0)

    def reiniciar(self, t):
        self.desp, self.ang, self.validez, self.t_valido = 0.0, 0.0, 0.0, t

    def actualizar(self, t, res):
        """Devuelve los segundos sin carril valido."""
        self.validez = res['validez']
        if res['valido']:
            self.desp, self.ang, self.t_valido = res['desp'], res['ang'], t
        return t - self.t_valido

    def observacion(self, sin_carril):
        return [self.desp, self.ang, self.validez,
                min(sin_carril / self.t_max, 1.0)]


def recompensa_carril(res, salida, parada):
    r = K_CARRIL * (1 - abs(res['desp'])) if res['valido'] else -K_SIN_CARRIL
    return r - K_SALIDA * salida - R_PARADA * parada
