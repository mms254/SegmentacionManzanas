"""M1: umbralización sobre un canal (tema 5).

Trabaja sobre `ImagenProcesada.gris`: el gris estándar en P0–P4 y el "gris de
manzana" en P5–P6. La manzana es la clase clara (umbral superior).

Métodos (todos del tema 5):
- "fijo": umbral global elegido a mano (o calibrado en train), `umbral_fijo`.
- "otsu": umbral global que maximiza la varianza entre clases (Otsu, 1979).
- "iterativo": umbral global iterativo, T = (μ_bajo + μ_alto)/2 hasta converger.
- "multiotsu": Otsu con tres clases; la manzana es la clase más clara.
- "adaptativo": umbral local = media de la ventana + offset.
- "niblack": T = m + k·s en la ventana.
- "sauvola": T = m·(1 + k·(s/R − 1)), R = 128 (Sauvola y Pietikäinen, 2000).

`offset` desplaza el umbral global (en niveles de gris). Es un modelo no
supervisado: no usa las máscaras para entrenar.
"""

from __future__ import annotations

from typing import Any

import cv2
import numpy as np

from src.modelos.base import ModeloBase
from src.preprocesado.pipelines import ImagenProcesada

METODOS = ("fijo", "otsu", "iterativo", "multiotsu", "adaptativo", "niblack", "sauvola")


def umbral_otsu(gris: np.ndarray) -> float:
    umbral, _ = cv2.threshold(gris, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    return float(umbral)


def umbral_iterativo(gris: np.ndarray, tolerancia: float = 0.5, max_iter: int = 100) -> float:
    hist = np.bincount(gris.ravel(), minlength=256).astype(np.float64)
    niveles = np.arange(256, dtype=np.float64)
    umbral = float((hist * niveles).sum() / hist.sum())
    for _ in range(max_iter):
        bajo = niveles <= umbral
        n_bajo, n_alto = hist[bajo].sum(), hist[~bajo].sum()
        if n_bajo == 0 or n_alto == 0:
            break
        media_baja = (hist[bajo] * niveles[bajo]).sum() / n_bajo
        media_alta = (hist[~bajo] * niveles[~bajo]).sum() / n_alto
        nuevo = 0.5 * (media_baja + media_alta)
        if abs(nuevo - umbral) < tolerancia:
            return float(nuevo)
        umbral = nuevo
    return float(umbral)


def umbrales_multiotsu(gris: np.ndarray) -> tuple[int, int]:
    """Dos umbrales (tres clases) que maximizan la varianza entre clases."""
    p = np.bincount(gris.ravel(), minlength=256).astype(np.float64)
    p /= p.sum()
    niveles = np.arange(256, dtype=np.float64)
    w = np.concatenate(([0.0], np.cumsum(p)))            # w[i] = P(nivel < i)
    m = np.concatenate(([0.0], np.cumsum(p * niveles)))  # momento acumulado
    media_total = m[-1]
    t1, t2 = np.meshgrid(np.arange(1, 256), np.arange(1, 256), indexing="ij")
    validos = t1 < t2
    w0, w1, w2 = w[t1], w[t2] - w[t1], 1.0 - w[t2]
    m0, m1, m2 = m[t1], m[t2] - m[t1], media_total - m[t2]
    with np.errstate(divide="ignore", invalid="ignore"):
        varianza = (
            np.where(w0 > 0, m0**2 / w0, 0)
            + np.where(w1 > 0, m1**2 / w1, 0)
            + np.where(w2 > 0, m2**2 / w2, 0)
        )
    varianza = np.where(validos, varianza, -np.inf)
    i, j = np.unravel_index(int(np.argmax(varianza)), varianza.shape)
    return int(t1[i, j]), int(t2[i, j])


def _media_y_desviacion(gris: np.ndarray, ventana: int) -> tuple[np.ndarray, np.ndarray]:
    datos = gris.astype(np.float64)
    media = cv2.boxFilter(datos, -1, (ventana, ventana), borderType=cv2.BORDER_REFLECT)
    media2 = cv2.boxFilter(datos * datos, -1, (ventana, ventana), borderType=cv2.BORDER_REFLECT)
    return media, np.sqrt(np.maximum(media2 - media * media, 0.0))


class Umbralizacion(ModeloBase):
    nombre = "M1_umbralizacion"
    params_por_defecto: dict[str, Any] = {
        "metodo": "otsu",
        "offset": 0.0,
        "ventana": 51,
        "k": 0.2,
        "umbral_fijo": 128,
    }
    rangos = {
        "metodo": ("cat", METODOS),
        "offset": ("float", -40.0, 40.0, False),
        "ventana": ("int", 15, 151, 4),
        "k": ("float", -0.5, 0.8, False),
        "umbral_fijo": ("int", 60, 250, 1),
    }

    def score_map(self, imagen: ImagenProcesada) -> np.ndarray:
        return imagen.gris

    def umbral(self, gris: np.ndarray) -> np.ndarray | float:
        metodo = self.params["metodo"]
        offset = float(self.params["offset"])
        if metodo == "fijo":
            return float(self.params["umbral_fijo"]) + offset
        if metodo == "otsu":
            return umbral_otsu(gris) + offset
        if metodo == "iterativo":
            return umbral_iterativo(gris) + offset
        if metodo == "multiotsu":
            return umbrales_multiotsu(gris)[1] - 1 + offset  # clase alta: nivel ≥ t2
        ventana = int(self.params["ventana"]) | 1
        media, desviacion = _media_y_desviacion(gris, ventana)
        k = float(self.params["k"])
        if metodo == "adaptativo":
            return media + offset
        if metodo == "niblack":
            return media + k * desviacion + offset
        if metodo == "sauvola":
            return media * (1.0 + k * (desviacion / 128.0 - 1.0)) + offset
        raise ValueError(f"Método de umbralización desconocido: {metodo}")

    def mascara_cruda(self, imagen: ImagenProcesada) -> np.ndarray:
        gris = imagen.gris
        return gris.astype(np.float64) > self.umbral(gris)
