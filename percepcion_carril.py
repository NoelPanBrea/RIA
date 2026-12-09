"""
Practica 3 - Deteccion del carril con OpenCV (basado en SeguirCarril de FRI).

Igual que en FRI: umbral de gris sobre la parte de abajo de la imagen y
lineas a izquierda y derecha. Cambios para la P3:
  * Solo percibe (no mueve el robot): el control lo aprende NEAT.
  * La ROI se divide en bandas; en cada fila se buscan tramos blancos con
    anchura de linea (asi funciona con lineas inclinadas y descarta
    manchas anchas como el propio guia) y se toma la mediana.
  * Las lineas se reparten a izquierda/derecha del centro del fotograma
    anterior (seguimiento), no de la mitad de la imagen.
  * Devuelve variables normalizadas y un indicador de validez.

Salidas de procesar():
  desp     centro del carril respecto al centro de la imagen en la banda
           de abajo, en semianchos de carril (+ = a la derecha). |d| > 1:
           la camara esta fuera de las lineas. Se recorta a [-1, 1]; el
           valor sin recortar va en desp_crudo.
  ang      angulo entre el centro de abajo y el de arriba / angulo_max_rad
  validez  media por banda (1 = dos lineas, 0.5 = una, 0 = ninguna); 0 si
           la imagen es vieja o casi todo es blanco (reflejos)
No depende de ROS: sirve en el entorno ROS y en ReSim.
"""

import math
import os
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import cv2
import numpy as np


class DetectorCarril:
    def __init__(self, cfg_carril, cfg_camara):
        self.cfg = cfg_carril
        self.ancho, self.alto = cfg_camara['resolucion_px']
        self.edad_max = cfg_camara['edad_max_s']
        y0, y1 = cfg_carril['roi_y_frac']
        self.y0, self.y1 = int(y0 * self.alto), int(y1 * self.alto)
        # ancho del carril en px en cada banda, de abajo arriba
        self.anchos = list(cfg_carril['ancho_carril_px'])
        self.reiniciar()

    def reiniciar(self):
        self.centros = [None] * len(self.anchos)

    def mascara(self, frame):
        img = cv2.resize(frame, (self.ancho, self.alto))
        gris = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        _, m = cv2.threshold(gris, self.cfg['umbral_gris'], 255,
                             cv2.THRESH_BINARY)
        return img, m

    def _lineas(self, banda, i):
        """(x_izq, x_der) de una banda, None si no se encuentra."""
        a_min, a_max = self.cfg['ancho_linea_px']
        centro = self.centros[i] if self.centros[i] is not None else self.ancho / 2
        w = self.anchos[i]
        izq, der = [], []
        for fila in banda:
            bordes = np.flatnonzero(np.diff(np.r_[0, fila > 0, 0]))
            xs = [(a + b - 1) / 2 for a, b in zip(bordes[::2], bordes[1::2])
                  if a_min <= b - a <= a_max]
            l = [x for x in xs if x < centro]
            r = [x for x in xs if x >= centro]
            if l:
                izq.append(min(l, key=lambda x: abs(x - (centro - w / 2))))
            if r:
                der.append(min(r, key=lambda x: abs(x - (centro + w / 2))))
        minimo = 0.3 * len(banda)       # la linea tiene que salir en el 30 % de filas
        return (np.median(izq) if len(izq) >= minimo else None,
                np.median(der) if len(der) >= minimo else None)

    def procesar(self, frame, edad=0.0):
        res = {'valido': False, 'validez': 0.0, 'desp': 0.0, 'desp_crudo': 0.0,
               'ang': 0.0, 'bandas': []}
        if frame is None:
            return res
        _, m = self.mascara(frame)
        roi = m[self.y0:self.y1]
        n = len(self.anchos)
        lim = np.linspace(self.y1, self.y0, n + 1).astype(int)
        puntos, centros = [], []
        for i in range(n):
            xi, xd = self._lineas(m[lim[i + 1]:lim[i]], i)
            w = self.anchos[i]
            if xi is not None and xd is not None:
                c, p = (xi + xd) / 2, 1.0
            elif xi is not None:
                c, p = xi + w / 2, 0.5
            elif xd is not None:
                c, p = xd - w / 2, 0.5
            else:
                c, p = None, 0.0
            y = (lim[i] + lim[i + 1]) / 2
            res['bandas'].append((y, xi, xd, c))
            puntos.append(p)
            if c is not None:
                centros.append((i, y, c))

        validez = float(np.mean(puntos))
        if len(centros) < 2:
            validez *= 0.5                       # sin angulo
        if edad > self.edad_max or (roi > 0).mean() > self.cfg['blanco_max_frac']:
            validez = 0.0
        res['validez'] = validez
        res['valido'] = validez >= self.cfg['validez_min']

        if centros:
            i, y_n, c_n = centros[0]
            res['desp_crudo'] = (c_n - self.ancho / 2) / (self.anchos[i] / 2)
            res['desp'] = float(np.clip(res['desp_crudo'], -1, 1))
        if len(centros) >= 2:
            _, y_f, c_f = centros[-1]
            ang = math.atan2(c_f - c_n, y_n - y_f) / self.cfg['angulo_max_rad']
            res['ang'] = float(np.clip(ang, -1, 1))
        if res['valido']:
            for i, _, c in centros:
                self.centros[i] = c
        return res


def dibujar(det, frame, res, guia=None, vertical=False):
    """Imagen de depuracion: deteccion encima de la imagen y mascara al lado
    (debajo con vertical). guia = (x0, y0, x1, y1, texto) para recuadrarlo."""
    img, m = det.mascara(frame)
    cv2.rectangle(img, (0, det.y0), (det.ancho - 1, det.y1 - 1), (255, 200, 0), 1)
    for y, xi, xd, c in res['bandas']:
        for x, color in ((xi, (255, 0, 0)), (xd, (0, 0, 255)), (c, (0, 255, 0))):
            if x is not None:
                cv2.circle(img, (int(x), int(y)), 4, color, -1)
    color = (0, 200, 0) if res['valido'] else (0, 0, 255)
    cv2.putText(img, 'val {:.2f} d {:+.2f} ang {:+.2f}'.format(
        res['validez'], res['desp'], res['ang']), (4, 14),
        cv2.FONT_HERSHEY_SIMPLEX, 0.4, color, 1, cv2.LINE_AA)
    if guia is not None:
        x0, y0, x1, y1, texto = guia
        cv2.rectangle(img, (int(x0), int(y0)), (int(x1), int(y1)), (0, 165, 255), 2)
        cv2.putText(img, texto, (int(x0), max(10, int(y0) - 4)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 165, 255), 1, cv2.LINE_AA)
    pila = np.vstack if vertical else np.hstack
    return pila([img, cv2.cvtColor(m, cv2.COLOR_GRAY2BGR)])


class Vista:
    """Ventana de OpenCV si hay pantalla; si no, http://localhost:puerto."""

    def __init__(self, puerto=8080):
        self.puerto = puerto
        self.ventana = os.name == 'nt' or bool(os.environ.get('DISPLAY'))
        self.jpeg, self.n = None, 0
        self.cond = threading.Condition()
        if not self.ventana:
            self._servidor()

    def _servidor(self):
        vista = self

        class Manejador(BaseHTTPRequestHandler):
            def log_message(self, *a):
                pass

            def do_GET(self):
                try:
                    if self.path != '/stream':
                        cuerpo = (b'<html><body style="background:#111;margin:0">'
                                  b'<img src="/stream" style="width:640px;'
                                  b'image-rendering:pixelated"></body></html>')
                        self.send_response(200)
                        self.send_header('Content-Type', 'text/html')
                        self.end_headers()
                        self.wfile.write(cuerpo)
                        return
                    self.send_response(200)
                    self.send_header('Content-Type',
                                     'multipart/x-mixed-replace; boundary=f')
                    self.end_headers()
                    visto = -1
                    while True:
                        with vista.cond:
                            vista.cond.wait_for(lambda: vista.n != visto, 2.0)
                            jpeg, visto = vista.jpeg, vista.n
                        if jpeg is not None:
                            self.wfile.write(b'--f\r\nContent-Type: image/jpeg\r\n\r\n'
                                             + jpeg + b'\r\n')
                except (BrokenPipeError, ConnectionResetError):
                    pass

        servidor = ThreadingHTTPServer(('0.0.0.0', self.puerto), Manejador)
        servidor.daemon_threads = True
        threading.Thread(target=servidor.serve_forever, daemon=True).start()
        print('Camara en directo: http://localhost:{}'.format(self.puerto))

    def mostrar(self, img):
        if self.ventana:
            try:
                cv2.imshow('Robobo - camara', img)
                cv2.waitKey(1)
                return
            except cv2.error:            # OpenCV sin interfaz grafica
                self.ventana = False
                self._servidor()
        ok, jpg = cv2.imencode('.jpg', img)
        if ok:
            with self.cond:
                self.jpeg, self.n = jpg.tobytes(), self.n + 1
                self.cond.notify_all()
