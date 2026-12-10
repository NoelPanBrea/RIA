"""
Camara virtual para ReSim: la imagen que veria la camara del Robobo sobre
la pista dibujada, para probar el detector de carril real en pygame.

Camara estenopeica a 'altura' m del suelo, inclinada 'inclinacion' rad
hacia abajo y con campo de vision horizontal 'fov_h'. Cada pixel lanza un
rayo; donde corta el suelo se toma el color de la textura (cv2.remap).
Pantalla de ReSim: y hacia abajo; la derecha del robot es
(-sin theta, cos theta).
"""

import math

import cv2
import numpy as np


class CamaraVirtual:
    def __init__(self, textura, px_por_m, ancho, alto, fov_h, inclinacion,
                 altura, color_fuera, color_cielo=(170, 150, 120)):
        self.textura, self.px_por_m = textura, px_por_m
        self.ancho, self.alto = ancho, alto
        self.inclinacion, self.altura = inclinacion, altura
        self.color_fuera, self.color_cielo = color_fuera, color_cielo
        self.f = (ancho / 2) / math.tan(fov_h / 2)
        u, v = np.meshgrid(np.arange(ancho) + 0.5, np.arange(alto) + 0.5)
        xc, yc = (u - ancho / 2) / self.f, (v - alto / 2) / self.f
        c, s = math.cos(inclinacion), math.sin(inclinacion)
        abajo = s + yc * c
        self.suelo = abajo > 1e-3
        t = np.where(self.suelo, altura / np.where(self.suelo, abajo, 1), 0)
        self.delante = (t * (c - yc * s)).astype(np.float32)    # m
        self.derecha = (t * xc).astype(np.float32)              # m

    def z_de_fila(self, frac):
        """Distancia por el suelo que se ve en la fila frac (0 arriba, 1 abajo)."""
        ang = self.inclinacion + math.atan((frac - 0.5) * self.alto / self.f)
        return self.altura / math.tan(ang)

    def proyectar(self, delante, derecha):
        """Pixel (u, v) de un punto del suelo en el marco del robot (m)."""
        c, s = math.cos(self.inclinacion), math.sin(self.inclinacion)
        zc = delante * c + self.altura * s
        return (self.ancho / 2 + self.f * derecha / zc,
                self.alto / 2 + self.f * (self.altura * c - delante * s) / zc)

    # ---------- guia como sprite ----------
    def cargar_guia(self, ruta, ancho_m=0.14, alto_px_max=400):
        """Carga el PNG (con alfa) del guia, visto desde atras.
        ancho_m: ancho real entre las ruedas (~14 cm en el Robobo)."""
        s = cv2.imread(ruta, cv2.IMREAD_UNCHANGED)
        if s is None:
            raise FileNotFoundError(f"No se pudo leer el sprite: {ruta}")
        if s.shape[2] == 3:
            s = np.dstack([s, np.full(s.shape[:2], 255, np.uint8)])
        ys, xs = np.where(s[:, :, 3] > 10)             # recortar al contenido
        s = s[ys.min():ys.max() + 1, xs.min():xs.max() + 1]
        if s.shape[0] > alto_px_max:                   # aligerar
            k = alto_px_max / s.shape[0]
            s = cv2.resize(s, None, fx=k, fy=k, interpolation=cv2.INTER_AREA)
        self.sprite = s
        self.sprite_ancho_m = ancho_m

    sprite = None

    def _dibujar_guia(self, img, x_m, y_m, theta, gx_m, gy_m):
        """Pega el sprite del guia (en gx_m, gy_m, metros) sobre img."""
        if self.sprite is None:
            return
        ux, uy = math.cos(theta), math.sin(theta)
        dx, dy = gx_m - x_m, gy_m - y_m
        delante = dx * ux + dy * uy
        derecha = -dx * uy + dy * ux
        zc = delante * math.cos(self.inclinacion) \
            + self.altura * math.sin(self.inclinacion)
        if zc < 0.05:                                  # detras de la camara
            return
        u, v = self.proyectar(delante, derecha)        # base del guia
        w = self.sprite_ancho_m * self.f / zc
        h = w * self.sprite.shape[0] / self.sprite.shape[1]
        w, h = int(round(w)), int(round(h))
        if w < 2 or h < 2 or w > 4 * self.ancho:
            return
        spr = cv2.resize(self.sprite, (w, h), interpolation=cv2.INTER_AREA)
        x0, y0 = int(round(u - w / 2)), int(round(v - h))   # base = suelo
        xa, ya = max(x0, 0), max(y0, 0)
        xb, yb = min(x0 + w, self.ancho), min(y0 + h, self.alto)
        if xa >= xb or ya >= yb:
            return
        spr = spr[ya - y0:yb - y0, xa - x0:xb - x0]
        a = spr[:, :, 3:4].astype(np.float32) / 255.0
        zona = img[ya:yb, xa:xb].astype(np.float32)
        img[ya:yb, xa:xb] = (spr[:, :, :3] * a + zona * (1 - a)).astype(np.uint8)

    def renderizar(self, x_m, y_m, theta, textura=None, guia=None):
        """guia = (gx_m, gy_m) posicion del guia en metros, o None."""
        ux, uy = math.cos(theta), math.sin(theta)
        k = self.px_por_m
        mx = (x_m + self.delante * ux - self.derecha * uy) * k
        my = (y_m + self.delante * uy + self.derecha * ux) * k
        img = cv2.remap(self.textura if textura is None else textura,
                        mx.astype(np.float32), my.astype(np.float32),
                        cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT,
                        borderValue=self.color_fuera)
        img[~self.suelo] = self.color_cielo
        if guia is not None:
            self._dibujar_guia(img, x_m, y_m, theta, *guia)
        # ruido = np.random.normal(0, 4, img.shape)
        return np.clip(img, 0, 255).astype(np.uint8)
