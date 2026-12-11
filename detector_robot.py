"""
Practica 3 - Deteccion del robot guia con OpenCV.

Version del detector de carril que, en vez de buscar lineas, busca el robot
que hay en el centro de la imagen (el de delante): cuerpo blanco + movil negro.

Pasos:
  1. Umbral de gris en la zona de busqueda: pixeles muy claros (cuerpo) y muy
     oscuros (movil). El asfalto (gris medio) queda fuera.
  2. Apertura sobre lo claro para quitar las lineas finas de la carretera.
  3. Cierre grande para unir cuerpo y movil en una sola mancha.
  4. Se elige la mancha mas grande y mas cercana al centro (o a la posicion
     anterior, como seguimiento).

Salidas de procesar():
  x        centro del robot respecto al centro de la imagen, en semianchos de
           imagen (+ = a la derecha), en [-1, 1]
  tam      anchura de la caja / anchura de la imagen (mas grande = mas cerca)
  caja     (x0, y0, x1, y1) en pixeles, o None
  validez  0..1 (relleno de la caja, 0 si no hay robot o la imagen es vieja)
No depende de ROS: sirve en el entorno ROS y en ReSim.
"""

import os
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import cv2
import numpy as np


class DetectorRobot:
    def __init__(self, cfg_robot, cfg_camara):
        self.cfg = cfg_robot
        self.ancho, self.alto = cfg_camara['resolucion_px']
        self.edad_max = cfg_camara['edad_max_s']
        # zona de busqueda (fracciones de la imagen)
        bx0, bx1 = (0, 1)#cfg_robot.get('busqueda_x_frac', (0.1, 0.9)) 
        by0, by1 = (0.2, 1)#cfg_robot.get('busqueda_y_frac', (0.0, 0.95))
        self.x0, self.x1 = int(bx0 * self.ancho), int(bx1 * self.ancho)
        self.y0, self.y1 = int(by0 * self.alto), int(by1 * self.alto)
        self.k_linea = cfg_robot.get('kernel_linea_px', 9)    # > ancho de linea
        self.k_union = cfg_robot.get('kernel_union_px', 15)   # une cuerpo y movil
        self.area_min = cfg_robot.get('area_min_frac', 0.002) * self.ancho * self.alto
        self.reiniciar()

    def reiniciar(self):
        self.ultimo_x = None

    def mascara(self, frame):
        img = cv2.resize(frame, (self.ancho, self.alto))
        gris = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        _, m = cv2.threshold(gris, self.cfg['umbral_gris'], 255,
                             cv2.THRESH_BINARY)
        m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((self.k_linea,)*2, np.uint8))
        m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((self.k_linea,)*2, np.uint8))
        zona = np.zeros_like(m)
        zona[self.y0:self.y1, self.x0:self.x1] = m[self.y0:self.y1, self.x0:self.x1]
        return img, zona

    def procesar(self, frame, edad=0.0):
        res = {'valido': False, 'validez': 0.0, 'x': 0.0, 'tam': 0.0, 'caja': None,
               'desp': 0.0, 'ang': 0.0, 'bandas': []}   # desp/ang/bandas: compat.
        if frame is None or edad > self.edad_max:
            return res
        _, m = self.mascara(frame)
        n, _, stats, cent = cv2.connectedComponentsWithStats(m, connectivity=8)
        ref = self.ancho / 2
        mejor, mejor_score = None, 0.0
        for i in range(1, n):
            x, y, w, h, area = stats[i]
            if area < self.area_min:
                continue
            dist = abs(cent[i][0] - ref) / self.ancho
            score = area / (1.0 + 4.0 * dist)       # grande y cerca de la referencia
            if score > mejor_score:
                mejor, mejor_score = i, score
        if mejor is None:
            return res

        x, y, w, h, area = stats[mejor]
        relleno = float(area) / (w * h)
        cx = x + w / 2
        res['caja'] = (x, y, x + w - 1, y + h - 1)
        res['x'] = float(np.clip((cx - self.ancho / 2) / (self.ancho / 2), -1, 1))
        res['tam'] = (w / self.ancho)
        res['validez'] = float(np.clip(relleno, 0, 1))
        res['valido'] = res['validez'] >= self.cfg['validez_min']
        res['desp'] = res['x']
        if res['valido']:
            self.ultimo_x = cx
        return res
   # alias por si otros modulos lo importan


def dibujar(det, frame, res, guia=None, vertical=False):
    """Imagen de depuracion: caja del robot encima de la imagen y mascara al
    lado (debajo con vertical). guia se mantiene por compatibilidad."""
    img, m = det.mascara(frame)
    cv2.rectangle(img, (det.x0, det.y0), (det.x1 - 1, det.y1 - 1), (255, 200, 0), 1)
    color = (0, 200, 0) if res['valido'] else (0, 0, 255)
    if res['caja'] is not None:
        x0, y0, x1, y1 = res['caja']
        cv2.rectangle(img, (int(x0), int(y0)), (int(x1), int(y1)), (0, 165, 255), 2)
        cv2.circle(img, (int((x0 + x1) / 2), int((y0 + y1) / 2)), 4, (0, 255, 0), -1)
    cv2.putText(img, 'val {:.2f} x {:+.2f} tam {:.2f}'.format(
        res['validez'], res['x'], res['tam']), (4, 14),
        cv2.FONT_HERSHEY_SIMPLEX, 0.4, color, 1, cv2.LINE_AA)
    if guia is not None:
        gx0, gy0, gx1, gy1, texto = guia
        cv2.rectangle(img, (int(gx0), int(gy0)), (int(gx1), int(gy1)), (0, 165, 255), 2)
        cv2.putText(img, texto, (int(gx0), max(10, int(gy0) - 4)),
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