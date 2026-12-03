import csv
import time
import numpy as np
import gymnasium as gym

class RegistroPasos(gym.Wrapper):
    """Escribe una fila por cada step() en un csv."""

    def __init__(self, env, ruta, configuracion='C4'):
        super().__init__(env)
        self.configuracion = configuracion
        self._f = open(ruta, 'w', newline='')
        self._w = csv.writer(self._f)
        n_act = int(np.prod(env.action_space.shape))
        n_obs = int(np.prod(env.observation_space.shape))
        self._w.writerow(
            ['t', 'configuracion', 'episodio', 'paso', 'recompensa',
             'terminado', 'truncado', 'visible', 'x', 'tam', 'en_banda',
             'choque', 'perdido', 'carril_valido', 'carril_validez',
             'carril_desp', 'carril_ang', 'salida_carril',
             'parada_operativa', 'v_cmd', 'w_cmd']
            + ['accion_{}'.format(i) for i in range(n_act)]
            + ['obs_{}'.format(i) for i in range(n_obs)])
        self._ep = 0
        self._paso = 0

    def reset(self, **kwargs):
        self._ep += 1
        self._paso = 0
        return self.env.reset(**kwargs)

    def step(self, accion):
        obs, r, term, trunc, info = self.env.step(accion)
        self._paso += 1
        g = info.get
        self._w.writerow(
            [round(time.time(), 3), self.configuracion, self._ep, self._paso,
             r, int(term), int(trunc),
             int(g('visible', 0)), g('x', 0), g('tam', 0),
             int(g('en_banda', 0)), int(g('choque', 0)), int(g('perdido', 0)),
             int(g('carril_valido', 0)), g('carril_validez', 0),
             g('carril_desp', 0), g('carril_ang', 0),
             int(g('salida_carril', 0)), int(g('parada_operativa', 0)),
             g('v_cmd', 0), g('w_cmd', 0)]
            + list(np.ravel(accion)) + list(np.ravel(obs)))
        self._f.flush()  # así no se pierde nada si haces Ctrl-C
        return obs, r, term, trunc, info

    def close(self):
        self._f.close()
        super().close()

