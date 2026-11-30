"""Evaluación de una combinación preprocesado + modelo con validación cruzada.

Flujo (el mismo para todos los experimentos):

1. Las imágenes se reducen a la escala de trabajo (config.IMAGE_SCALE).
2. En cada pliegue se copia la configuración de preprocesado y el modelo; si
   aprenden algo (retroproyección, umbral calibrado...) se ajustan con las 80
   imágenes de entrenamiento.
3. Para cada imagen de validación se calculan `score_map` y `predict`, se
   amplían a la resolución original y se comparan con la máscara ORIGINAL.
4. Métricas de cada pliegue (sumando la matriz de confusión de sus 20
   imágenes) y su media ± desviación; además, ROC-AUC y AP "fuera de pliegue"
   (cada imagen puntuada por el modelo que no la ha visto) y F1 por variedad.

El test externo se evalúa una sola vez, al final, con el modelo reentrenado
con las 100 imágenes.
"""

from __future__ import annotations

import copy
import time
from dataclasses import dataclass, field

import cv2
import numpy as np

from config import IMAGE_SCALE
from src.metricas.curvas import curves_from_histograms, score_histograms
from src.metricas.pixel import pixel_metrics

METRICAS = ("f1", "iou", "mcc", "precision", "recall")


@dataclass
class Muestra:
    image_id: str
    variedad: str
    imagen: np.ndarray            # RGB a la escala de trabajo
    mascara: np.ndarray           # bool a la escala de trabajo (para entrenar)
    mascara_original: np.ndarray  # bool a resolución original (para evaluar)


def reducir(sample, escala: float = IMAGE_SCALE) -> Muestra:
    """Convierte un DatasetSample en una Muestra a la escala de trabajo."""
    mascara_original = sample.mask > 0
    if escala == 1:
        return Muestra(sample.image_id, sample.variety, sample.image, mascara_original, mascara_original)
    alto, ancho = sample.mask.shape
    nuevo_tamano = (int(round(ancho * escala)), int(round(alto * escala)))
    imagen = cv2.resize(sample.image, nuevo_tamano, interpolation=cv2.INTER_AREA)
    mascara = cv2.resize(sample.mask.astype(np.uint8), nuevo_tamano, interpolation=cv2.INTER_NEAREST) > 0
    return Muestra(sample.image_id, sample.variety, imagen, mascara, mascara_original)


def preparar_muestras(samples, escala: float = IMAGE_SCALE) -> dict[str, Muestra]:
    """Diccionario image_id → Muestra reducida."""
    muestras = {}
    for sample in samples:
        muestras[sample.image_id] = reducir(sample, escala)
    return muestras


def ampliar(mapa: np.ndarray, forma: tuple, interpolacion: int) -> np.ndarray:
    """Lleva un mapa de la escala de trabajo a la resolución original."""
    if mapa.shape == forma:
        return mapa
    return cv2.resize(mapa, (forma[1], forma[0]), interpolation=interpolacion)


def ajustar(pipeline, modelo, entrenamiento: list[Muestra]) -> None:
    """Ajusta el preprocesado y después el modelo con las imágenes de entrenamiento."""
    imagenes = []
    mascaras = []
    for muestra in entrenamiento:
        imagenes.append(muestra.imagen)
        mascaras.append(muestra.mascara)
    pipeline.fit(imagenes, mascaras)
    procesadas = []
    for imagen in imagenes:
        procesadas.append(pipeline.aplicar(imagen))
    modelo.fit(procesadas, mascaras)


def predecir(pipeline, modelo, muestra: Muestra) -> tuple[np.ndarray, np.ndarray, float]:
    """Máscara y mapa de puntuación a resolución original, y segundos empleados."""
    inicio = time.perf_counter()
    procesada = pipeline.aplicar(muestra.imagen)
    prediccion = modelo.predict(procesada)
    segundos = time.perf_counter() - inicio
    forma = muestra.mascara_original.shape
    prediccion = ampliar(prediccion.astype(np.uint8), forma, cv2.INTER_NEAREST) > 0
    puntuacion = ampliar(modelo.score_map(procesada), forma, cv2.INTER_LINEAR)
    return prediccion, puntuacion, segundos


@dataclass
class Resultado:
    filas: list = field(default_factory=list)     # una por imagen
    resumen: dict = field(default_factory=dict)   # una fila para la tabla
    curvas: dict = field(default_factory=dict)    # ROC/PR fuera de pliegue
    por_pliegue: dict = field(default_factory=dict)  # métrica -> lista con un valor por pliegue


def sumar_confusion(filas: list) -> dict:
    total = {"tp": 0, "fp": 0, "tn": 0, "fn": 0}
    for fila in filas:
        for clave in total:
            total[clave] += fila[clave]
    return total


def dividir(numerador: float, denominador: float) -> float:
    if denominador == 0:
        return 0.0
    return numerador / denominador


def metricas_de_confusion(total: dict) -> dict:
    """F1, IoU, MCC, precisión y recall a partir de la matriz de confusión sumada."""
    tp = total["tp"]
    fp = total["fp"]
    tn = total["tn"]
    fn = total["fn"]
    denominador_mcc = np.sqrt(float(tp + fp) * (tp + fn) * (tn + fp) * (tn + fn))
    return {
        "f1": dividir(2 * tp, 2 * tp + fp + fn),
        "iou": dividir(tp, tp + fp + fn),
        "mcc": dividir(tp * tn - fp * fn, denominador_mcc),
        "precision": dividir(tp, tp + fp),
        "recall": dividir(tp, tp + fn),
    }


def validacion_cruzada(pipeline, modelo, muestras: dict, pliegues, muestras_evaluacion: dict | None = None,
                       con_curvas: bool = True) -> Resultado:
    """Evalúa (pipeline, modelo) con los pliegues de `stratified_kfold`.

    `muestras_evaluacion` permite evaluar en otras versiones de las imágenes de
    validación (por ejemplo, con ruido añadido) sin tocar el entrenamiento.
    """
    if muestras_evaluacion is None:
        muestras_evaluacion = muestras
    resultado = Resultado()
    for metrica in METRICAS:
        resultado.por_pliegue[metrica] = []
    histograma_manzana = np.zeros(256, dtype=np.int64)
    histograma_fondo = np.zeros(256, dtype=np.int64)
    histogramas_variedad = {}
    tiempos = []

    for numero_pliegue in range(len(pliegues)):
        pliegue = pliegues[numero_pliegue]
        pipeline_pliegue = copy.deepcopy(pipeline)
        modelo_pliegue = copy.deepcopy(modelo)
        entrenamiento = []
        for image_id in pliegue.train:
            entrenamiento.append(muestras[image_id])
        ajustar(pipeline_pliegue, modelo_pliegue, entrenamiento)

        filas_pliegue = []
        for image_id in pliegue.validation:
            muestra = muestras_evaluacion[image_id]
            prediccion, puntuacion, segundos = predecir(pipeline_pliegue, modelo_pliegue, muestra)
            tiempos.append(segundos)
            fila = {"pliegue": numero_pliegue, "image_id": image_id, "variedad": muestra.variedad,
                    "tiempo_s": segundos}
            fila.update(pixel_metrics(muestra.mascara_original, prediccion))
            filas_pliegue.append(fila)
            if con_curvas:
                manzana, fondo = score_histograms(puntuacion, muestra.mascara_original)
                histograma_manzana += manzana
                histograma_fondo += fondo
                if muestra.variedad not in histogramas_variedad:
                    histogramas_variedad[muestra.variedad] = [np.zeros(256, np.int64), np.zeros(256, np.int64)]
                histogramas_variedad[muestra.variedad][0] += manzana
                histogramas_variedad[muestra.variedad][1] += fondo

        metricas_pliegue = metricas_de_confusion(sumar_confusion(filas_pliegue))
        for metrica in METRICAS:
            resultado.por_pliegue[metrica].append(metricas_pliegue[metrica])
        resultado.filas.extend(filas_pliegue)

    for metrica in METRICAS:
        resultado.resumen[metrica] = float(np.mean(resultado.por_pliegue[metrica]))
        resultado.resumen[metrica + "_std"] = float(np.std(resultado.por_pliegue[metrica]))
    for variedad in ("amarilla", "roja"):
        filas_variedad = []
        for fila in resultado.filas:
            if fila["variedad"] == variedad:
                filas_variedad.append(fila)
        if filas_variedad:
            resultado.resumen["f1_" + variedad] = metricas_de_confusion(sumar_confusion(filas_variedad))["f1"]
    resultado.resumen["tiempo_medio_s"] = float(np.mean(tiempos))

    if con_curvas:
        resultado.curvas = curves_from_histograms(histograma_manzana, histograma_fondo)
        resultado.resumen["roc_auc"] = resultado.curvas["roc_auc"]
        resultado.resumen["pr_auc"] = resultado.curvas["average_precision"]
        for variedad, (manzana, fondo) in histogramas_variedad.items():
            resultado.resumen["pr_auc_" + variedad] = curves_from_histograms(manzana, fondo)["average_precision"]
    return resultado
