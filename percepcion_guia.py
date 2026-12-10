"""Deteccion del robot guia por umbral (sin red neuronal).
Sirve igual en ReSim y con el robot real: recibe un frame BGR."""

import cv2
import numpy as np


class DetectorGuia:
    def __init__(self, cfg_guia, cfg_camara):
        c = cfg_guia or {}
        self.ancho, self.alto = cfg_camara['resolucion_px']
        self.umbral = c.get('umbral_gris', 205)      # > gris del suelo exterior
        self.ancho_min = int(c.get('ancho_min_px', 12))   # > ancho de una linea
        self.area_min = c.get('area_min_px', 150)
        self.relleno_min = c.get('relleno_min', 0.35)

    def mascara(self, frame):
        img = cv2.resize(frame, (self.ancho, self.alto))
        gris = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        _, m = cv2.threshold(gris, self.umbral, 255, cv2.THRESH_BINARY)
        # quita lo estrecho (lineas del carril)
        m = cv2.morphologyEx(m, cv2.MORPH_OPEN, cv2.getStructuringElement(
            cv2.MORPH_RECT, (self.ancho_min, 1)))
        # une huecos (ruedas oscuras, sombras, ruido)
        m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, cv2.getStructuringElement(
            cv2.MORPH_RECT, (7, 7)))
        return img, m

    def detectar(self, frame):
        """None si no se ve; si no, dict con caja (x0, y0, x1, y1), cx, cy, w, h."""
        if frame is None:
            return None
        _, m = self.mascara(frame)
        n, _, st, _ = cv2.connectedComponentsWithStats(m, connectivity=8)
        mejor = None
        for i in range(1, n):
            x, y, w, h, a = st[i]
            if a < self.area_min or a / float(w * h) < self.relleno_min:
                continue
            if mejor is None or a > mejor[4]:
                mejor = (x, y, w, h, a)
        if mejor is None:
            return None
        x, y, w, h, a = mejor
        return {'caja': (x, y, x + w, y + h), 'cx': x + w / 2.0,
                'cy': y + h / 2.0, 'w': float(w), 'h': float(h)}