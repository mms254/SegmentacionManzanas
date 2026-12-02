"""Estimación y simulación de ruido.

La estimación se usa en el EDA para saber cuánto ruido tienen las imágenes
reales; la simulación, en el experimento de robustez del preprocesado.
"""

import cv2
import numpy as np

# Máscara laplaciana de suma cero de Immerkær (1996)
MASCARA_IMMERKAER = np.array([[1, -2, 1], [-2, 4, -2], [1, -2, 1]], dtype=np.float64)


def estimar_ruido_gaussiano(gris):
    """σ del ruido gaussiano (Immerkær, 1996).

    Se convoluciona con una máscara laplaciana de suma cero: en las zonas
    suaves la respuesta es casi solo ruido. σ = sqrt(π/2) · Σ|I * N| / (6 (W−2)(H−2)).
    """
    gris = np.asarray(gris, dtype=np.float64)
    alto, ancho = gris.shape
    respuesta = cv2.filter2D(gris, -1, MASCARA_IMMERKAER, borderType=cv2.BORDER_REFLECT)
    respuesta = respuesta[1:-1, 1:-1]
    return float(np.sqrt(np.pi / 2) * np.abs(respuesta).sum() / (6 * (ancho - 2) * (alto - 2)))


def fraccion_ruido_impulsivo(gris, diferencia=80):
    """Fracción de píxeles casi negros o casi blancos que difieren mucho de su mediana 3×3."""
    gris = np.asarray(gris, dtype=np.uint8)
    mediana = cv2.medianBlur(gris, 3)
    aislados = np.abs(gris.astype(np.int16) - mediana.astype(np.int16)) > diferencia
    extremos = (gris <= 10) | (gris >= 245)
    return float(np.mean(aislados & extremos))


def anadir_sal_y_pimienta(imagen, cantidad, generador):
    """Pone a 0 o a 255 (en todos los canales) una fracción `cantidad` de los píxeles."""
    ruidosa = np.array(imagen, copy=True)
    posiciones = generador.random(imagen.shape[:2]) < cantidad
    valores = generador.choice(np.array([0, 255], dtype=imagen.dtype), size=int(posiciones.sum()))
    if imagen.ndim == 3:
        ruidosa[posiciones] = valores[:, None]
    else:
        ruidosa[posiciones] = valores
    return ruidosa


def anadir_ruido_gaussiano(imagen, sigma, generador):
    """Suma ruido N(0, σ²) y recorta a 0–255."""
    ruidosa = imagen.astype(np.float64) + generador.normal(0.0, sigma, imagen.shape)
    return np.clip(np.round(ruidosa), 0, 255).astype(np.uint8)
