"""Filtros de reducción de ruido.

Todas las funciones reciben una imagen uint8 (RGB o de un canal) y devuelven
otra del mismo tamaño y tipo. Sus argumentos son los hiperparámetros que
expone `pipelines.py` (valores por defecto en E2, rangos de Optuna en E4).

- filtro_media: media en una ventana k×k. Suavizado de referencia.
- filtro_gaussiano: media ponderada por una gaussiana; indicado para el ruido
  gaussiano del sensor.
- filtro_mediana: mediana en una ventana k×k; elimina el ruido sal y pimienta
  y los brillos puntuales sin emborronar tanto los bordes.
- filtro_bilateral: pondera por cercanía espacial y por parecido de color, así
  suaviza dentro de la manzana sin mezclarla con las hojas (Tomasi y
  Manduchi, 1998).
"""

import cv2


def ventana_impar(k):
    """Los filtros de OpenCV necesitan ventanas impares: 4 pasa a 5."""
    k = int(k)
    if k < 1:
        raise ValueError("El tamaño de ventana debe ser positivo.")
    if k % 2 == 0:
        k = k + 1
    return k


def filtro_media(imagen, k=3):
    k = ventana_impar(k)
    return cv2.blur(imagen, (k, k))


def filtro_gaussiano(imagen, k=5, sigma=1.0):
    k = ventana_impar(k)
    return cv2.GaussianBlur(imagen, (k, k), sigmaX=float(sigma), sigmaY=float(sigma))


def filtro_mediana(imagen, k=3):
    return cv2.medianBlur(imagen, ventana_impar(k))


def filtro_bilateral(imagen, d=7, sigma_color=40.0, sigma_espacio=5.0):
    return cv2.bilateralFilter(imagen, int(d), float(sigma_color), float(sigma_espacio))


FILTROS = {
    "media": filtro_media,
    "gaussiano": filtro_gaussiano,
    "mediana": filtro_mediana,
    "bilateral": filtro_bilateral,
}
