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

    def renderizar(self, x_m, y_m, theta, textura=None):
        """Imagen BGR con la camara en (x_m, y_m) mirando hacia theta."""
        ux, uy = math.cos(theta), math.sin(theta)
        k = self.px_por_m
        mx = (x_m + self.delante * ux - self.derecha * uy) * k
        my = (y_m + self.delante * uy + self.derecha * ux) * k
        img = cv2.remap(self.textura if textura is None else textura,
                        mx.astype(np.float32), my.astype(np.float32),
                        cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT,
                        borderValue=self.color_fuera)
        img[~self.suelo] = self.color_cielo
        ruido = np.random.normal(0, 4, img.shape)
        return np.clip(img + ruido, 0, 255).astype(np.uint8)
