"""Transformaciones de contraste e iluminación.

Las imágenes en color se modifican solo en su luminosidad (L* de Lab) para no
alterar el color, que es lo que separa la manzana del fondo (EDA, sección 5).
Entrada y salida: uint8 RGB o de un canal.
"""

import cv2
import numpy as np


def luminosidad(imagen):
    """L* de una imagen RGB, o la propia imagen si ya es de un canal."""
    if imagen.ndim == 2:
        return imagen
    return cv2.cvtColor(imagen, cv2.COLOR_RGB2LAB)[:, :, 0]


def cambiar_luminosidad(imagen, nueva_luminosidad):
    """Sustituye L* y vuelve a RGB; con un canal devuelve el canal nuevo."""
    if imagen.ndim == 2:
        return nueva_luminosidad
    lab = cv2.cvtColor(imagen, cv2.COLOR_RGB2LAB)
    lab[:, :, 0] = nueva_luminosidad
    return cv2.cvtColor(lab, cv2.COLOR_LAB2RGB)


def correccion_gamma(imagen, gamma=0.8):
    """Ley de potencia s = 255·(r/255)^γ. γ < 1 aclara las sombras."""
    if gamma <= 0:
        raise ValueError("gamma debe ser positivo.")
    niveles = np.arange(256) / 255.0
    tabla = np.clip(np.round(255.0 * niveles ** gamma), 0, 255).astype(np.uint8)
    return cambiar_luminosidad(imagen, cv2.LUT(luminosidad(imagen), tabla))


def transformada_logaritmica(imagen):
    """s = c·log(1 + r), con c tal que 255 → 255."""
    c = 255.0 / np.log(256.0)
    tabla = np.clip(np.round(c * np.log1p(np.arange(256))), 0, 255).astype(np.uint8)
    return cambiar_luminosidad(imagen, cv2.LUT(luminosidad(imagen), tabla))


def ecualizacion_histograma(imagen):
    """Ecualización global del histograma de la luminosidad."""
    return cambiar_luminosidad(imagen, cv2.equalizeHist(luminosidad(imagen)))


def clahe(imagen, limite=2.0, rejilla=8):
    """CLAHE (Zuiderveld, 1994) sobre L*: ecualiza por regiones y limita el
    contraste para no amplificar el ruido; útil con zonas de sol y de sombra."""
    operador = cv2.createCLAHE(clipLimit=float(limite), tileGridSize=(int(rejilla), int(rejilla)))
    return cambiar_luminosidad(imagen, operador.apply(luminosidad(imagen)))

