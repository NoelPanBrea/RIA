#!/usr/bin/env python3
"""
Practica 1 - Entrenar y probar el seguimiento del guia con NEAT.

    python3 p2_seguir_entrenar.py --calibrar
    python3 p2_seguir_entrenar.py --comprobar
    python3 p2_seguir_entrenar.py --aleatorio --episodios 5
    python3 p2_seguir_entrenar.py --entrenar --generaciones 20
    python3 p2_seguir_entrenar.py --evaluar --episodios 5
    python3 p2_seguir_entrenar.py --evaluar --modelo mejor_genoma.pkl

Ajuste fino de un genoma ya entrenado (por ejemplo en pygame):
    python3 p2_seguir_entrenar.py --entrenar --desde mejor_genoma.pkl \
        --modelo mejor_genoma_ft.pkl --poblacion 8 --generaciones 4 \
        --episodios-fit 2

--evaluar carga un genoma NEAT guardado en un .pkl, tanto el generado por
el simulador de pygame (sim_seguir_neat.py) como el de --entrenar.
IMPORTANTE: el config.txt debe ser el mismo con el que se entreno
(7 entradas, 2 salidas, misma activacion).

P3: el entorno se elige con --perfil (perfiles/perfil_sim.json o
perfil_real.json); de el salen tambien el modelo y el config de NEAT
(config_p3.txt, 11 entradas). Un genoma de la P2 sirve como --desde.
    python3 p2_seguir_entrenar.py --calibrar --capturas capturas_carril
    python3 p2_seguir_entrenar.py --evaluar --perfil perfiles/perfil_real.json \
        --configuracion C4

--ver ensena en directo lo que ve el robot (camara con el carril y el guia
recuadrado, mascara debajo) al calibrar, entrenar, evaluar o en aleatorio:
en una ventana si hay pantalla; si no, en http://localhost:8080.
    python3 p3_seguir_entrenar.py --calibrar --ver
    python3 p3_seguir_entrenar.py --evaluar --ver --perfil perfiles/perfil_real.json
"""

import argparse
import copy
import itertools
import os
import pickle
import time
import math

import neat
import numpy as np

from p3_seguir_env import RoboboSeguirEnv, calibrar
from p3_modelwrapper import RegistroPasos
from p3_comun import cargar_perfil, N_OBS
from percepcion_carril import Vista

RUTA_PERFIL = 'perfiles/perfil_sim.json'
RUTA_LOGS = 'logs_P3'


# =====================================================================
# NEAT: configuracion, carga de genomas y politica
# =====================================================================

def cargar_config(ruta):
    if not os.path.exists(ruta):
        raise SystemExit('No existe el fichero de configuracion {}.'
                         .format(ruta))
    return neat.config.Config(neat.DefaultGenome,
                              neat.DefaultReproduction,
                              neat.DefaultSpeciesSet,
                              neat.DefaultStagnation,
                              ruta)


def construir_poblacion(config):
    population = neat.Population(config)
    population.add_reporter(neat.StdOutReporter(True))
    population.add_reporter(neat.StatisticsReporter())
    return population


def poblacion_desde_genoma(config, semilla):
    """Poblacion inicial para el ajuste fino: una copia exacta del genoma
    de partida y el resto copias con una mutacion."""
    population = construir_poblacion(config)
    gc = config.genome_config
    # los nodos nuevos no deben repetir claves de los nodos de la semilla
    gc.node_indexer = itertools.count(max(list(semilla.nodes) + [0]) + 1)
    for i, clave in enumerate(list(population.population)):
        g = copy.deepcopy(semilla)
        g.key = clave
        g.fitness = None
        if i > 0:
            g.mutate(gc)
        population.population[clave] = g
    population.species.speciate(config, population.population,
                                population.generation)
    return population


def jugar_episodio(env, politica):
    """Juega un episodio y devuelve la recompensa total."""
    obs, _ = env.reset()
    total = 0.0
    terminado = truncado = False
    while not (terminado or truncado):
        obs, r, terminado, truncado, _ = env.step(politica(obs))
        total += r
    return total


def guardar_genoma(genoma, ruta):
    carpeta = os.path.dirname(ruta)
    if carpeta:
        os.makedirs(carpeta, exist_ok=True)
    with open(ruta, 'wb') as f:
        pickle.dump(genoma, f)


def cargar_genoma(ruta):
    """Carga un genoma guardado con pickle (simulador o entrenamiento)."""
    if not os.path.exists(ruta):
        raise SystemExit('No existe {}. Hay que entrenar primero o indicar '
                         'el modelo con --modelo.'.format(ruta))
    with open(ruta, 'rb') as f:
        genoma = pickle.load(f)
    if not hasattr(genoma, 'nodes') or not hasattr(genoma, 'connections'):
        raise SystemExit('{} no contiene un genoma de NEAT.'.format(ruta))
    return genoma


def crear_politica(genoma, config):
    """Devuelve una funcion obs -> accion a partir de un genoma."""
    n_in = config.genome_config.num_inputs
    n_out = config.genome_config.num_outputs
    if n_in != N_OBS or n_out != 2:
        raise SystemExit('El config tiene {} entradas y {} salidas; el '
                         'entorno necesita {} y 2.'.format(n_in, n_out, N_OBS))
    net = neat.nn.FeedForwardNetwork.create(genoma, config)

    def politica(obs):
        # tanh da valores en [-1, 1]; el entorno ademas hace clip
        return np.asarray(net.activate(list(obs)), dtype=np.float32)

    return politica


# =====================================================================
# Modos de ejecucion
# =====================================================================

def modo_comprobar(args):
    """Verifica que el entorno cumple el contrato de Gymnasium."""
    from stable_baselines3.common.env_checker import check_env

    env = crear_env(args)
    try:
        check_env(env, warn=True)
        print('\nEl entorno cumple la interfaz de Gymnasium.')
    finally:
        env.close()


def modo_aleatorio(args):
    """Ejecuta episodios con acciones aleatorias (linea base)."""
    env = crear_env(args)
    try:
        resumen(env, politica=None, episodios=args.episodios,
                titulo='POLITICA ALEATORIA')
    finally:
        env.close()


def modo_entrenar(args):
    """Entrena con NEAT directamente sobre el entorno (simulador Robobo
    o robot real). Cada genoma juega --episodios-fit episodios.

    Con --desde es un ajuste fino: se parte de un genoma ya entrenado y al
    final se compara con el y se guarda el mejor de los dos."""
    config = cargar_config(args.config)
    if args.poblacion:
        config.pop_size = args.poblacion
    semilla = None
    if args.desde:
        if os.path.abspath(args.desde) == os.path.abspath(args.modelo):
            raise SystemExit('--desde y --modelo no pueden ser el mismo '
                             'fichero.')
        semilla = cargar_genoma(args.desde)

    os.makedirs(RUTA_LOGS, exist_ok=True)
    env = crear_env(args)
    env = RegistroPasos(env, os.path.join(RUTA_LOGS, 'pasos.csv'),
                        args.configuracion)
    estado = {'mejor_fit': -1e18}

    def evaluar_genomas(genomes, cfg):
        for _, g in genomes:
            politica = crear_politica(g, cfg)
            # media de varios episodios para que no gane el que tiene suerte
            total = float(np.mean([jugar_episodio(env, politica)
                                   for _ in range(args.episodios_fit)]))
            g.fitness = total
            if total > estado['mejor_fit']:
                estado['mejor_fit'] = total
                guardar_genoma(g, args.modelo)   # guarda el mejor hasta ahora

    try:
        if semilla is not None:
            population = poblacion_desde_genoma(config, semilla)
        else:
            population = construir_poblacion(config)
        winner = population.run(evaluar_genomas, args.generaciones)

        if semilla is not None and args.validar > 0:
            # original contra ajustado, alternados, con episodios nuevos
            pol_orig = crear_politica(semilla, config)
            pol_nuevo = crear_politica(winner, config)
            r_orig, r_nuevo = [], []
            for _ in range(args.validar):
                r_orig.append(jugar_episodio(env, pol_orig))
                r_nuevo.append(jugar_episodio(env, pol_nuevo))
            print('\nValidacion ({} episodios cada uno): original {:.2f}   '
                  'ajustado {:.2f}'.format(args.validar, np.mean(r_orig),
                                           np.mean(r_nuevo)))
            if np.mean(r_nuevo) <= np.mean(r_orig):
                print('El ajuste fino no mejora: se guarda el original.')
                winner = semilla

        guardar_genoma(winner, args.modelo)
        print('\nGenoma guardado en', args.modelo)
    finally:
        env.close()


def modo_evaluar(args):
    """Carga un genoma NEAT (.pkl) y lo ejecuta sin explorar."""
    config = cargar_config(args.config)
    genoma = cargar_genoma(args.modelo)
    politica = crear_politica(genoma, config)

    os.makedirs(RUTA_LOGS, exist_ok=True)
    env = RegistroPasos(crear_env(args),
                        os.path.join(RUTA_LOGS, 'evaluacion.csv'),
                        args.configuracion)
    try:
        resumen(env, politica=politica, episodios=args.episodios,
                titulo='GENOMA NEAT ({})'.format(os.path.basename(args.modelo)))
    finally:
        env.close()


# =====================================================================
# Ejecucion de episodios y metricas
# =====================================================================

class ContadorParadas:
    """Paradas del guia y paradas superadas, estimadas con lo que hace el
    seguidor (no hay posicion del guia en el robot real): una parada es
    que el seguidor se queda casi quieto (v < 15 % de v_max) viendo al guia
    durante al menos T_MIN_S; se supera si despues vuelve a avanzar
    (v > 40 % de v_max) viendo al guia, sin chocar ni perderlo."""

    T_MIN_S = 1.0

    def __init__(self, v_max):
        self.v_max = v_max
        self.paradas = self.superadas = 0
        self.estado, self.t = 'marcha', 0.0

    def actualizar(self, t, v, visible, choque):
        quieto = visible and v < 0.15 * self.v_max
        if self.estado == 'marcha' and quieto:
            self.estado, self.t = 'quieto', t
        elif self.estado == 'quieto':
            if not quieto:
                self.estado = 'marcha'
            elif t - self.t >= self.T_MIN_S:
                self.estado = 'parada'
                self.paradas += 1
        elif self.estado == 'parada':
            if choque:
                self.estado = 'marcha'           # no superada
            elif visible and v > 0.4 * self.v_max:
                self.superadas += 1
                self.estado = 'marcha'


def guardar_recorrido(fila):
    """Una fila por recorrido en logs_P3/recorridos.csv (se va anadiendo)."""
    import csv
    os.makedirs(RUTA_LOGS, exist_ok=True)
    ruta = os.path.join(RUTA_LOGS, 'recorridos.csv')
    nuevo = not os.path.exists(ruta)
    with open(ruta, 'a', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(fila))
        if nuevo:
            w.writeheader()
        w.writerow(fila)


def resumen(env, politica, episodios, titulo):
    """Ejecuta episodios e imprime como ha ido cada uno. Ademas de lo de
    la P2, cuenta las metricas del enunciado de la P3 por recorrido:
    completado sin intervencion, salidas de carril, contactos con el guia y
    paradas del guia superadas (estimadas, ver ContadorParadas). Cada
    recorrido se anade a logs_P3/recorridos.csv."""
    base = env.unwrapped
    configuracion = getattr(env, 'configuracion', '')
    entorno = 'sim' if base.cli_reset is not None else 'real'
    salidas_ep, contactos_ep, paradas_ep, superadas_ep = [], [], [], []
    recompensas = []
    longitudes = []
    frac_visible = []
    frac_banda = []
    frac_grad = []
    grad = []
    sep = []
    choques = 0
    perdidos = 0
    paradas = 0
    frac_carril = []
    frac_fuera = []
    t_total = 0.0

    print('\n' + titulo)
    print('-' * len(titulo))

    for ep in range(episodios):
        # obs, _ = env.reset()
        obs, _, _, _, _ = env.step(env.action_space.sample())
        total = 0.0
        pasos = 0
        n_visible = 0
        sep_cnt = 0
        n_banda = 0
        n_grad = 0
        grad_cnt = 0
        n_carril = 0
        n_fuera = 0
        n_salidas = 0
        n_contactos = 0
        fuera_ant = choque_ant = False
        contador = ContadorParadas(base.v_max * base.escala_v)
        info = {}
        terminado = False
        truncado = False
        t0 = time.time()

        while not (terminado or truncado):
            if politica is None:
                accion = env.action_space.sample()
            else:
                accion = politica(obs)
            obs, r, terminado, truncado, info = env.step(accion)
            angle = abs(math.degrees(math.atan(info['x'] * math.tan(math.radians(60) / 2))))
            total += r
            pasos += 1
            n_grad += 1 if angle < 15 else 0
            grad_cnt += angle
            n_visible += int(info['visible'])
            n_banda += int(info['en_banda'])
            sep_cnt += info['tam'] 
            n_carril += int(info['carril_valido'])
            n_fuera += int(info['salida_carril'])
            # salidas y contactos: cada vez que empiezan, no cada paso
            n_salidas += int(info['salida_carril'] and not fuera_ant)
            n_contactos += int(info['choque'] and not choque_ant)
            fuera_ant, choque_ant = info['salida_carril'], info['choque']
            contador.actualizar(time.time(), info['v_cmd'], info['visible'],
                                info['choque'])

        t_total += time.time() - t0
        recompensas.append(total)
        longitudes.append(pasos)
        frac_visible.append(100.0 * n_visible / pasos)
        frac_banda.append(100.0 * n_banda / pasos)
        frac_grad.append(100 * n_grad / pasos)
        grad.append(grad_cnt / pasos)
        sep.append(sep_cnt / pasos)
        frac_carril.append(100.0 * n_carril / pasos)
        frac_fuera.append(100.0 * n_fuera / pasos)


        if info.get('choque'):
            choques += 1
            desenlace = 'choque'
        elif info.get('perdido'):
            perdidos += 1
            desenlace = 'guia perdido'
        elif info.get('parada_operativa'):
            paradas += 1
            desenlace = 'parada operativa'
        else:
            desenlace = 'tiempo agotado'
        salidas_ep.append(n_salidas)
        contactos_ep.append(n_contactos)
        paradas_ep.append(contador.paradas)
        superadas_ep.append(contador.superadas)
        guardar_recorrido({
            'fecha': time.strftime('%Y-%m-%d %H:%M:%S'), 'entorno': entorno,
            'configuracion': configuracion, 'titulo': titulo,
            'recorrido': ep + 1, 'pasos': pasos,
            'duracion_s': round(time.time() - t0, 1), 'desenlace': desenlace,
            'sin_intervencion': int(desenlace == 'tiempo agotado'),
            'salidas_carril': n_salidas,
            'pct_pasos_fuera_carril': round(frac_fuera[-1], 1),
            'contactos': n_contactos, 'paradas_guia': contador.paradas,
            'paradas_superadas': contador.superadas,
            'recompensa': round(total, 2)})

        print('episodio {:2d}   pasos {:3d}   recompensa {:8.2f}   '
              've al guia {:5.1f} %   en banda {:5.1f} % separación media {:8.2f} '
              'en ángulo {:5.1f} % ángulo medio {:8.2f} carril valido {:5.1f} % '
              'fuera de carril {:5.1f} %   salidas {}   contactos {}   '
              'paradas superadas {}/{}    {}'
              .format(ep + 1, pasos, total, frac_visible[-1],
                      frac_banda[-1], sep[-1], frac_grad[-1], grad[-1],
                      frac_carril[-1], frac_fuera[-1], n_salidas, n_contactos,
                      contador.superadas, contador.paradas, desenlace))

    completos = episodios - choques - perdidos - paradas
    print('\nrecompensa media   {:.2f}  (desviacion {:.2f})'
          .format(float(np.mean(recompensas)), float(np.std(recompensas))))
    print('longitud media     {:.1f} pasos'.format(float(np.mean(longitudes))))
    print('duracion del paso  {:.2f} s'.format(t_total / sum(longitudes)))
    print('ve al guia         {:.1f} % de los pasos'
          .format(float(np.mean(frac_visible))))
    print('en banda           {:.1f} % de los pasos'
          .format(float(np.mean(frac_banda))))
    print('separación media           {:.1f}'
          .format(float(np.mean(sep))))
    print('en angulo           {:.1f} % de los pasos'
          .format(float(np.mean(frac_grad))))
    print('ángulo medio           {:.1f}'
          .format(float(np.mean(grad))))
    print('carril valido      {:.1f} % de los pasos'
          .format(float(np.mean(frac_carril))))
    print('fuera de carril    {:.1f} % de los pasos'
          .format(float(np.mean(frac_fuera))))
    print('sin fallo          {}/{}'.format(completos, episodios))
    print('choques            {}/{}'.format(choques, episodios))
    print('guia perdido       {}/{}'.format(perdidos, episodios))
    print('paradas operativas {}/{}'.format(paradas, episodios))
    print('\nMetricas de la P3 (por recorrido; tambien en {}/recorridos.csv)'
          .format(RUTA_LOGS))
    print('sin intervencion   {}/{}'.format(completos, episodios))
    print('salidas de carril  {:.2f} por recorrido'.format(float(np.mean(salidas_ep))))
    print('contactos          {:.2f} por recorrido'.format(float(np.mean(contactos_ep))))
    print('paradas superadas  {}/{} (estimadas)'.format(sum(superadas_ep),
                                                      sum(paradas_ep)))


# =====================================================================
# Construccion del entorno y linea de ordenes
# =====================================================================

def crear_env(args):
    return RoboboSeguirEnv(
        args.perfil,
        pasos_max=args.pasos_max,
        usar_simulador=args.perfil['usar_simulador'] and not args.sin_simulador,
        verbose=args.detalle,
        vista=args.vista)


def main():
    p = argparse.ArgumentParser(
        description='Practica 2 de RIA: seguimiento del robot guia (NEAT)')

    modo = p.add_mutually_exclusive_group(required=True)
    modo.add_argument('--calibrar', action='store_true',
                      help='imprime la deteccion del guia, los IR y el carril')
    modo.add_argument('--comprobar', action='store_true',
                      help='verifica la interfaz del entorno')
    modo.add_argument('--aleatorio', action='store_true',
                      help='ejecuta episodios con acciones aleatorias')
    modo.add_argument('--entrenar', action='store_true',
                      help='entrena con NEAT sobre el entorno')
    modo.add_argument('--evaluar', action='store_true',
                      help='carga un genoma .pkl y lo ejecuta')

    p.add_argument('--generaciones', type=int, default=20,
                   help='generaciones de NEAT al entrenar')
    p.add_argument('--desde', default=None,
                   help='genoma .pkl del que partir al entrenar (ajuste fino)')
    p.add_argument('--poblacion', type=int, default=None,
                   help='tamano de la poblacion al entrenar (por defecto, '
                        'el pop_size del config.txt)')
    p.add_argument('--episodios-fit', type=int, default=1,
                   help='episodios por genoma al entrenar (se promedia)')
    p.add_argument('--validar', type=int, default=3,
                   help='con --desde: episodios para comparar al final el '
                        'genoma ajustado con el original (0 = no comparar)')
    p.add_argument('--episodios', type=int, default=5,
                   help='episodios al evaluar / aleatorio')
    p.add_argument('--pasos-max', type=int, default=400,
                   help='longitud maxima de un episodio')
    p.add_argument('--sin-simulador', action='store_true',
                   help='no usar el modulo sim; el robot se repone a mano')
    p.add_argument('--detalle', action='store_true',
                   help='imprime una linea por paso')
    p.add_argument('--modelo', default=None,
                   help='genoma .pkl (por defecto politica.modelo del perfil)')
    p.add_argument('--config', default=None,
                   help='config de NEAT (por defecto politica.config_neat)')
    p.add_argument('--perfil', default=RUTA_PERFIL,
                   help='perfil JSON del entorno (simulacion o real)')
    p.add_argument('--configuracion', default='C4',
                   help='configuracion del guia (C1-C4), va a los registros')
    p.add_argument('--capturas', default=None,
                   help='con --calibrar: carpeta donde guardar la deteccion')
    p.add_argument('--ver', nargs='?', type=int, const=8080, default=None,
                   metavar='PUERTO',
                   help='ver en directo la camara con el carril y el guia '
                        '(ventana o http://localhost:PUERTO, 8080 por defecto)')

    args = p.parse_args()
    args.perfil = cargar_perfil(args.perfil)
    args.modelo = args.modelo or args.perfil['politica']['modelo']
    args.config = args.config or args.perfil['politica']['config_neat']
    args.vista = Vista(args.ver) if args.ver else None

    if args.calibrar:
        calibrar(args.perfil, args.capturas, args.vista)
    elif args.comprobar:
        modo_comprobar(args)
    elif args.aleatorio:
        modo_aleatorio(args)
    elif args.entrenar:
        modo_entrenar(args)
    elif args.evaluar:
        modo_evaluar(args)


if __name__ == '__main__':
    main()