"""Postprocesado de la máscara predicha (temas 3 y 5), común a todos los modelos.

1. Apertura morfológica: quita píxeles sueltos y puentes finos (hierba, ruido).
2. Cierre morfológico: rellena huecos pequeños dentro de la manzana (brillos).
3. Componentes conexas: se descartan las de área menor que `area_min` (manzanas
   lejanas no anotadas, EDA §10) y las poco redondas (circularidad normalizada
   respecto a un disco digital por debajo de `circularidad_min`: hierbas y
   tallos iluminados, alargados e irregulares).

`separar_manzanas` (watershed sobre la transformada de distancia) se usará
para las métricas por objeto: ~17 % de las manzanas están fusionadas (EDA §8).

Los tamaños están en píxeles a la escala de trabajo (0,5), donde r ≈ 6 px.
"""

from __future__ import annotations

from typing import Any

import cv2
import numpy as np

from src.metricas.objeto import _shape_measures, disc_reference

PARAMS_POR_DEFECTO: dict[str, Any] = {
    "apertura": 3,
    "cierre": 5,
    "area_min": 20,
    "circularidad_min": 0.0,
}

RANGOS: dict[str, tuple] = {
    "apertura": ("int", 1, 5, 2),
    "cierre": ("int", 1, 9, 2),
    "area_min": ("int", 0, 120, 10),
    "circularidad_min": ("float", 0.0, 0.8, False),
}


def _elemento(k: int) -> np.ndarray:
    return cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (int(k), int(k)))


def filtrar_componentes(
    mascara: np.ndarray, area_min: int = 0, circularidad_min: float = 0.0
) -> np.ndarray:
    mascara_u8 = np.asarray(mascara, dtype=bool).astype(np.uint8)
    n, etiquetas, stats, _ = cv2.connectedComponentsWithStats(mascara_u8, connectivity=8)
    if n <= 1:
        return mascara_u8.astype(bool)
    areas = stats[1:, cv2.CC_STAT_AREA]
    conservar = np.zeros(n, dtype=bool)
    conservar[1:] = areas >= area_min
    if circularidad_min > 0:
        for etiqueta in np.flatnonzero(conservar):
            x, y, w, h, area = (int(v) for v in stats[etiqueta])
            componente = (etiquetas[y : y + h, x : x + w] == etiqueta).astype(np.uint8)
            circularidad, _ = _shape_measures(componente)
            referencia, _ = disc_reference(float(np.sqrt(area / np.pi)))
            if not np.isfinite(circularidad) or circularidad / referencia < circularidad_min:
                conservar[etiqueta] = False
    return conservar[etiquetas]


def postprocesar(
    mascara: np.ndarray,
    apertura: int = PARAMS_POR_DEFECTO["apertura"],
    cierre: int = PARAMS_POR_DEFECTO["cierre"],
    area_min: int = PARAMS_POR_DEFECTO["area_min"],
    circularidad_min: float = PARAMS_POR_DEFECTO["circularidad_min"],
) -> np.ndarray:
    resultado = np.asarray(mascara, dtype=bool).astype(np.uint8)
    if apertura and apertura > 1:
        resultado = cv2.morphologyEx(resultado, cv2.MORPH_OPEN, _elemento(apertura))
    if cierre and cierre > 1:
        resultado = cv2.morphologyEx(resultado, cv2.MORPH_CLOSE, _elemento(cierre))
    return filtrar_componentes(resultado, area_min, circularidad_min)


def separar_manzanas(mascara: np.ndarray, distancia_min: float = 0.5) -> np.ndarray:
    """Watershed sobre la transformada de distancia: etiqueta cada manzana.

    Los marcadores son los máximos de la distancia por encima de
    `distancia_min` × máximo local de su componente. Devuelve una imagen de
    etiquetas int32 (0 = fondo).
    """
    mascara_u8 = np.asarray(mascara, dtype=bool).astype(np.uint8)
    if not mascara_u8.any():
        return np.zeros(mascara_u8.shape, dtype=np.int32)
    distancia = cv2.distanceTransform(mascara_u8, cv2.DIST_L2, 5)
    n, etiquetas = cv2.connectedComponents(mascara_u8, connectivity=8)
    maximo = np.zeros(n, dtype=np.float32)
    np.maximum.at(maximo, etiquetas.ravel(), distancia.ravel())
    nucleos = (distancia >= distancia_min * maximo[etiquetas]) & (mascara_u8 > 0)
    _, marcadores = cv2.connectedComponents(nucleos.astype(np.uint8), connectivity=8)
    marcadores = marcadores + 1
    marcadores[(mascara_u8 > 0) & ~nucleos] = 0
    relieve = cv2.cvtColor(
        cv2.normalize(-distancia, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8),
        cv2.COLOR_GRAY2BGR,
    )
    marcadores = cv2.watershed(relieve, marcadores.astype(np.int32))
    marcadores[marcadores <= 1] = 0
    return marcadores
