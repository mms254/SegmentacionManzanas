"""Postprocesado de la máscara predicha, común a todos los modelos.

1. Apertura morfológica: quita píxeles sueltos y puentes finos (hierba, ruido).
2. Cierre morfológico: rellena huecos pequeños dentro de la manzana (brillos).
3. Relleno de huecos: rellena los huecos interiores de hasta `huecos_max`
   píxeles. Muchas manzanas amarillas se detectan como anillos, porque su
   centro sobreexpuesto pierde el color (notebook de preprocesado, sección 5).
4. Componentes conexas: se descartan las de área menor que `area_min` (manzanas
   lejanas no anotadas, EDA §10) y las poco redondas (circularidad normalizada
   respecto a un disco digital por debajo de `circularidad_min`: hierbas y
   tallos iluminados, alargados e irregulares).

`separar_manzanas` (watershed sobre la transformada de distancia) separa las
manzanas que se tocan, para las métricas por objeto: ≈ 17 % de las manzanas
están fusionadas (EDA §8).

Los tamaños están en píxeles a la escala de trabajo (0,5), donde r ≈ 6 px.
"""

import cv2
import numpy as np

from src.metricas.objeto import medidas_componentes

PARAMS_POR_DEFECTO = {
    "apertura": 3,
    "cierre": 5,
    "huecos_max": 200,
    "area_min": 20,
    "circularidad_min": 0.0,
}

RANGOS = {
    "apertura": ("int", 1, 5, 2),
    "cierre": ("int", 1, 9, 2),
    "huecos_max": ("int", 0, 400, 50),
    "area_min": ("int", 0, 120, 10),
    "circularidad_min": ("float", 0.0, 0.8, False),
}


def elemento_eliptico(k):
    return cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (int(k), int(k)))


def filtrar_componentes(mascara, area_min=0, circularidad_min=0.0):
    """Conserva las componentes con área ≥ area_min y circularidad normalizada ≥ circularidad_min."""
    mascara = np.asarray(mascara, dtype=bool).astype(np.uint8)
    _, etiquetas, estadisticas, _ = cv2.connectedComponentsWithStats(mascara, connectivity=8)
    conservar = estadisticas[:, cv2.CC_STAT_AREA] >= area_min
    conservar[0] = False   # la etiqueta 0 es el fondo

    if circularidad_min > 0:
        # medidas_componentes etiqueta igual (8-vecindad), así que la fila k es la etiqueta k + 1
        formas = medidas_componentes(mascara)
        for k in range(len(formas)):
            circularidad = formas[k]["circularidad_norm"]
            if not np.isfinite(circularidad) or circularidad < circularidad_min:
                conservar[k + 1] = False
    return conservar[etiquetas]


def rellenar_huecos(mascara, area_max):
    """Rellena los huecos interiores (zonas de fondo rodeadas de máscara) de hasta `area_max` píxeles.

    Los huecos son las componentes del fondo que no tocan el borde de la imagen.
    El fondo se etiqueta con 4-vecindad, la complementaria de la 8-vecindad de la máscara.
    """
    mascara = np.asarray(mascara, dtype=bool)
    fondo = (~mascara).astype(np.uint8)
    _, etiquetas, estadisticas, _ = cv2.connectedComponentsWithStats(fondo, connectivity=4)
    es_hueco = estadisticas[:, cv2.CC_STAT_AREA] <= area_max
    es_hueco[0] = False   # etiqueta 0: los píxeles de la máscara
    # Las componentes que tocan el borde no son huecos
    bordes = [etiquetas[0, :], etiquetas[-1, :], etiquetas[:, 0], etiquetas[:, -1]]
    for borde in bordes:
        es_hueco[np.unique(borde)] = False
    return mascara | es_hueco[etiquetas]


def postprocesar(mascara, apertura=3, cierre=5, huecos_max=200, area_min=20, circularidad_min=0.0):
    """Aplica los cuatro pasos del postprocesado; un tamaño de 1 o 0 desactiva el paso."""
    resultado = np.asarray(mascara, dtype=bool).astype(np.uint8)
    if apertura > 1:
        resultado = cv2.morphologyEx(resultado, cv2.MORPH_OPEN, elemento_eliptico(apertura))
    if cierre > 1:
        resultado = cv2.morphologyEx(resultado, cv2.MORPH_CLOSE, elemento_eliptico(cierre))
    if huecos_max > 0:
        resultado = rellenar_huecos(resultado, huecos_max)
    return filtrar_componentes(resultado, area_min, circularidad_min)


def separar_manzanas(mascara, fraccion_nucleo=0.5):
    """Watershed sobre la transformada de distancia: etiqueta cada manzana.

    En cada componente, los núcleos son los píxeles cuya distancia al fondo es al
    menos `fraccion_nucleo` × la distancia máxima de esa componente. Cada núcleo
    es una semilla y el watershed reparte el resto de píxeles. Devuelve una
    imagen de etiquetas int32 (0 = fondo).
    """
    mascara = np.asarray(mascara, dtype=bool).astype(np.uint8)
    if not mascara.any():
        return np.zeros(mascara.shape, dtype=np.int32)
    distancia = cv2.distanceTransform(mascara, cv2.DIST_L2, 5)

    numero, etiquetas = cv2.connectedComponents(mascara, connectivity=8)
    nucleos = np.zeros(mascara.shape, dtype=np.uint8)
    for etiqueta in range(1, numero):
        componente = etiquetas == etiqueta
        maximo = distancia[componente].max()
        nucleos[componente & (distancia >= fraccion_nucleo * maximo)] = 1

    _, marcadores = cv2.connectedComponents(nucleos, connectivity=8)
    marcadores = marcadores + 1                        # el fondo pasa a ser la etiqueta 1
    marcadores[(mascara > 0) & (nucleos == 0)] = 0     # 0 = zona que reparte el watershed
    relieve = cv2.normalize(-distancia, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
    marcadores = cv2.watershed(cv2.cvtColor(relieve, cv2.COLOR_GRAY2BGR), marcadores.astype(np.int32))
    marcadores[marcadores <= 1] = 0                    # fondo y líneas divisorias
    marcadores[marcadores > 1] -= 1
    return marcadores
