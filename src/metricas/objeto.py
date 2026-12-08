"""Medidas por objeto: componentes conexas de una máscara.

Se usa en el EDA para describir las manzanas anotadas, en el filtro de forma
del postprocesado y servirá para las métricas por manzana.
"""

import cv2
import numpy as np


def medidas_forma(componente):
    """Circularidad 4piA/P² y solidez A/A_convexa del contorno externo de una componente."""
    contornos, _ = cv2.findContours(componente, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    contorno = contornos[0]
    for candidato in contornos[1:]:
        if cv2.contourArea(candidato) > cv2.contourArea(contorno):
            contorno = candidato
    area = float(cv2.contourArea(contorno))
    perimetro = float(cv2.arcLength(contorno, True))
    area_convexa = float(cv2.contourArea(cv2.convexHull(contorno)))
    circularidad = float("nan")
    if area > 0 and perimetro > 0:
        circularidad = 4 * np.pi * area / perimetro ** 2
    solidez = float("nan")
    if area_convexa > 0:
        solidez = area / area_convexa
    return circularidad, solidez


REFERENCIAS_DISCO = {}   # radio --> (circularidad, solidez), para no recalcularlas


def referencia_disco(radio):
    """Circularidad y solidez de un disco DIGITAL perfecto del mismo radio.

    En contornos pixelados el perímetro se sobreestima (escalones), así que un
    círculo perfecto de radio 12 px da 4πA/P² ≈ 0,86, no 1. Dividir por esta
    referencia da medidas normalizadas: 1 = tan redondo como un disco digital.
    """
    clave = round(radio * 2) / 2
    if clave not in REFERENCIAS_DISCO:
        lado = int(2 * clave + 7)
        disco = np.zeros((lado, lado), dtype=np.uint8)
        cv2.circle(disco, (lado // 2, lado // 2), max(1, int(round(clave))), 1, -1)
        REFERENCIAS_DISCO[clave] = medidas_forma(disco)
    return REFERENCIAS_DISCO[clave]


def medidas_componentes(mascara):
    """Área, radio equivalente, circularidad y solidez de cada componente (8-vecindad)."""
    mascara = np.asarray(mascara, dtype=bool).astype(np.uint8)
    numero, etiquetas, estadisticas, _ = cv2.connectedComponentsWithStats(mascara, connectivity=8)
    filas = []
    for etiqueta in range(1, numero):
        x = int(estadisticas[etiqueta, cv2.CC_STAT_LEFT])
        y = int(estadisticas[etiqueta, cv2.CC_STAT_TOP])
        ancho = int(estadisticas[etiqueta, cv2.CC_STAT_WIDTH])
        alto = int(estadisticas[etiqueta, cv2.CC_STAT_HEIGHT])
        area = int(estadisticas[etiqueta, cv2.CC_STAT_AREA])
        componente = (etiquetas[y:y + alto, x:x + ancho] == etiqueta).astype(np.uint8)
        circularidad, solidez = medidas_forma(componente)
        radio = float(np.sqrt(area / np.pi))
        circularidad_disco, solidez_disco = referencia_disco(radio)
        filas.append({
            "area": float(area),
            "radio_equivalente": radio,
            "ancho": float(ancho),
            "alto": float(alto),
            "circularidad": circularidad,
            "solidez": solidez,
            "circularidad_norm": circularidad / circularidad_disco,
            "solidez_norm": solidez / solidez_disco,
        })
    return filas
