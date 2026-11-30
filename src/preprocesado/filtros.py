"""Filtros de reducción de ruido (tema 3) y filtro de Kalman por filas (tema 9).

Todas las funciones son puras: reciben una imagen uint8 (RGB o un canal) y
devuelven otra del mismo tamaño y tipo. Sus argumentos son los hiperparámetros
que expone `pipelines.py` (valores por defecto en E2, rangos de Optuna en E4).

- filtro_media: media en ventana k×k. Suavizado de referencia.
- filtro_gaussiano: media ponderada por una gaussiana; indicado para ruido
  gaussiano del sensor.
- filtro_mediana: mediana en ventana k×k; elimina ruido sal y pimienta y brillos
  especulares puntuales sin emborronar tanto los bordes.
- filtro_bilateral: pondera por cercanía espacial y por parecido de intensidad,
  así suaviza dentro de la manzana sin mezclarla con las hojas (Tomasi y
  Manduchi, 1998).
- filtro_kalman: filtro de Kalman escalar aplicado a cada fila y cada columna
  como si fueran secuencias (ver la función).
"""

from __future__ import annotations

import cv2
import numpy as np


def _ventana_impar(k: int) -> int:
    k = int(k)
    if k < 1:
        raise ValueError("El tamaño de ventana debe ser positivo.")
    return k if k % 2 == 1 else k + 1


def filtro_media(imagen: np.ndarray, k: int = 3) -> np.ndarray:
    k = _ventana_impar(k)
    return cv2.blur(imagen, (k, k))


def filtro_gaussiano(imagen: np.ndarray, k: int = 5, sigma: float = 1.0) -> np.ndarray:
    k = _ventana_impar(k)
    return cv2.GaussianBlur(imagen, (k, k), sigmaX=float(sigma), sigmaY=float(sigma))


def filtro_mediana(imagen: np.ndarray, k: int = 3) -> np.ndarray:
    return cv2.medianBlur(imagen, _ventana_impar(k))


def filtro_bilateral(
    imagen: np.ndarray, d: int = 7, sigma_color: float = 40.0, sigma_espacio: float = 5.0
) -> np.ndarray:
    return cv2.bilateralFilter(imagen, int(d), float(sigma_color), float(sigma_espacio))


def _kalman_1d(secuencias: np.ndarray, q: float, r: float) -> np.ndarray:
    """Kalman escalar de modelo constante sobre el eje 0 (vectorizado en el resto).

    Predicción:   x⁻ = x,           P⁻ = P + Q
    Actualización: K = P⁻ / (P⁻ + R), x = x⁻ + K (z − x⁻), P = (1 − K) P⁻
    """
    salida = np.empty_like(secuencias)
    estado = secuencias[0].copy()
    covarianza = np.full(secuencias.shape[1:], r, dtype=np.float64)
    salida[0] = estado
    for t in range(1, secuencias.shape[0]):
        prediccion_cov = covarianza + q
        ganancia = prediccion_cov / (prediccion_cov + r)
        estado = estado + ganancia * (secuencias[t] - estado)
        covarianza = (1.0 - ganancia) * prediccion_cov
        salida[t] = estado
    return salida


def _kalman_ida_vuelta(secuencias: np.ndarray, q: float, r: float) -> np.ndarray:
    """Media de la pasada hacia delante y la pasada hacia atrás.

    Una sola pasada arrastra el valor anterior (retraso) y desplaza los bordes
    en el sentido del recorrido; promediar las dos direcciones lo compensa.
    """
    ida = _kalman_1d(secuencias, q, r)
    vuelta = _kalman_1d(secuencias[::-1], q, r)[::-1]
    return 0.5 * (ida + vuelta)


def filtro_kalman(imagen: np.ndarray, q: float = 20.0, r: float = 100.0) -> np.ndarray:
    """Filtro de Kalman (tema 9) usado como suavizado espacial.

    El tema presenta Kalman para seguir un estado a lo largo del tiempo. Aquí
    cada fila (y después cada columna) se trata como una secuencia: el "estado"
    es la intensidad real del píxel, el modelo de proceso dice que cambia poco
    de un píxel al siguiente (varianza Q) y la "medida" es el valor observado,
    con ruido de varianza R. La ganancia K decide cuánto se confía en cada
    medida frente a la predicción.

    Con Q y R constantes la ganancia converge a un valor fijo y el filtro se
    comporta como un suavizado exponencial: Q/R grande → sigue los bordes y
    suaviza poco; Q/R pequeño → suaviza mucho y emborrona. Es una limitación
    que conviene comentar: Kalman está pensado para secuencias temporales, no
    para imágenes estáticas, y por eso se compara con los filtros del tema 3.
    """
    if q <= 0 or r <= 0:
        raise ValueError("Q y R deben ser positivos.")
    datos = np.asarray(imagen, dtype=np.float64)
    # Filas: recorre columnas (eje 1) → se pasa ese eje al frente.
    filtrado = np.moveaxis(_kalman_ida_vuelta(np.moveaxis(datos, 1, 0), q, r), 0, 1)
    # Columnas: recorre filas (eje 0).
    filtrado = _kalman_ida_vuelta(filtrado, q, r)
    return np.clip(np.round(filtrado), 0, 255).astype(np.uint8)


FILTROS = {
    "media": filtro_media,
    "gaussiano": filtro_gaussiano,
    "mediana": filtro_mediana,
    "bilateral": filtro_bilateral,
    "kalman": filtro_kalman,
}
