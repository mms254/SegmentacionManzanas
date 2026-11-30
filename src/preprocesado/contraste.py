"""Transformaciones de contraste e iluminación (temas 3 y 6).

Las imágenes en color se modifican solo en su canal de luminosidad (L* de Lab o
Y de YCrCb) para no alterar el color, que es lo que separa la manzana del fondo
(EDA, sección 5). Entrada y salida: uint8 RGB o de un canal.
"""

from __future__ import annotations

import cv2
import numpy as np


def _aplicar_a_luminancia(imagen: np.ndarray, transformar) -> np.ndarray:
    if imagen.ndim == 2:
        return transformar(imagen)
    lab = cv2.cvtColor(imagen, cv2.COLOR_RGB2LAB)
    lab[:, :, 0] = transformar(lab[:, :, 0])
    return cv2.cvtColor(lab, cv2.COLOR_LAB2RGB)


def correccion_gamma(imagen: np.ndarray, gamma: float = 0.8) -> np.ndarray:
    """Ley de potencia s = 255·(r/255)^γ. γ < 1 aclara sombras (contraluz)."""
    if gamma <= 0:
        raise ValueError("gamma debe ser positivo.")
    tabla = np.clip(np.round(255.0 * (np.arange(256) / 255.0) ** gamma), 0, 255)
    tabla = tabla.astype(np.uint8)
    return _aplicar_a_luminancia(imagen, lambda canal: cv2.LUT(canal, tabla))


def transformada_logaritmica(imagen: np.ndarray) -> np.ndarray:
    """s = c·log(1 + r), con c tal que 255 → 255."""
    c = 255.0 / np.log(256.0)
    tabla = np.clip(np.round(c * np.log1p(np.arange(256))), 0, 255).astype(np.uint8)
    return _aplicar_a_luminancia(imagen, lambda canal: cv2.LUT(canal, tabla))


def ecualizacion_histograma(imagen: np.ndarray) -> np.ndarray:
    """Ecualización global del histograma de la luminosidad."""
    return _aplicar_a_luminancia(imagen, cv2.equalizeHist)


def clahe(imagen: np.ndarray, limite: float = 2.0, rejilla: int = 8) -> np.ndarray:
    """CLAHE (Zuiderveld, 1994) sobre L*: ecualiza por regiones y limita el
    contraste para no amplificar ruido; útil con zonas de sol y de sombra."""
    operador = cv2.createCLAHE(clipLimit=float(limite), tileGridSize=(int(rejilla), int(rejilla)))
    return _aplicar_a_luminancia(imagen, operador.apply)


CONTRASTE = {
    "gamma": correccion_gamma,
    "log": transformada_logaritmica,
    "ecualizacion": ecualizacion_histograma,
    "clahe": clahe,
}
