"""Evaluación de una combinación preprocesado + modelo con validación cruzada.

Flujo (el mismo para todos los experimentos):

1. Las imágenes se reducen a la escala de trabajo (config.IMAGE_SCALE).
2. En cada pliegue se copian la configuración de preprocesado y el modelo; si
   aprenden algo (retroproyección, umbral calibrado...) se ajustan con las 80
   imágenes de entrenamiento.
3. Para cada imagen de validación se calculan la máscara y el mapa de
   puntuación, se amplían a la resolución original y se comparan con la
   máscara original.
4. Métricas de cada pliegue (sumando la matriz de confusión de sus 20
   imágenes) y su media +- desviación; además, ROC-AUC y AP "fuera de pliegue"
   (cada imagen puntuada por el modelo que no la ha visto) y F1 por variedad.

El test externo se evalúa una sola vez, al final, con el modelo reentrenado
con las 100 imágenes.
"""

import copy
import time

import cv2
import numpy as np

from config import IMAGE_SCALE
from src.metricas.curvas import curvas_desde_histogramas, histogramas_puntuacion
from src.metricas.pixel import metricas_de_confusion, metricas_pixel, sumar_conteos

METRICAS = ("f1", "iou", "mcc", "precision", "recall")


class Muestra:
    """Una imagen a la escala de trabajo, con su máscara reducida (para entrenar) y la original (para evaluar)."""

    def __init__(self, id_imagen, variedad, imagen, mascara, mascara_original):
        self.id_imagen = id_imagen
        self.variedad = variedad
        self.imagen = imagen
        self.mascara = mascara
        self.mascara_original = mascara_original


def reducir(dato, escala=IMAGE_SCALE):
    """Convierte un 'Dato' del dataset en una 'Muestra' a la escala de trabajo."""
    if escala == 1:
        return Muestra(dato.id_imagen, dato.variedad, dato.imagen, dato.mascara, dato.mascara)
    alto, ancho = dato.mascara.shape
    nuevo_tamano = (int(round(ancho * escala)), int(round(alto * escala)))
    imagen = cv2.resize(dato.imagen, nuevo_tamano, interpolation=cv2.INTER_AREA)
    mascara = cv2.resize(dato.mascara.astype(np.uint8), nuevo_tamano, interpolation=cv2.INTER_NEAREST) > 0
    return Muestra(dato.id_imagen, dato.variedad, imagen, mascara, dato.mascara)


def preparar_muestras(datos, escala=IMAGE_SCALE):
    """Diccionario id_imagen --> Muestra reducida."""
    muestras = {}
    for dato in datos:
        muestras[dato.id_imagen] = reducir(dato, escala)
    return muestras


def ampliar(mapa, forma, interpolacion):
    """Lleva un mapa de la escala de trabajo a la resolución original."""
    if mapa.shape == forma:
        return mapa
    return cv2.resize(mapa, (forma[1], forma[0]), interpolation=interpolacion)


def ajustar(pipeline, modelo, entrenamiento):
    """Ajusta el preprocesado y después el modelo con las muestras de entrenamiento."""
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


def predecir(pipeline, modelo, muestra):
    """Máscara y mapa de puntuación a resolución original, y segundos empleados."""
    inicio = time.perf_counter()
    procesada = pipeline.aplicar(muestra.imagen)
    prediccion, puntuacion = modelo.predecir(procesada)
    segundos = time.perf_counter() - inicio
    forma = muestra.mascara_original.shape
    prediccion = ampliar(prediccion.astype(np.uint8), forma, cv2.INTER_NEAREST) > 0
    puntuacion = ampliar(puntuacion, forma, cv2.INTER_LINEAR)
    return prediccion, puntuacion, segundos


class Resultado:
    def __init__(self):
        self.filas = []          # una por imagen
        self.resumen = {}        # una fila para la tabla
        self.curvas = {}         # ROC/PR fuera de pliegue
        self.por_pliegue = {}    # métrica --> lista con un valor por pliegue


def validacion_cruzada(pipeline, modelo, muestras, pliegues, muestras_evaluacion=None, con_curvas=True):
    """Evalúa (pipeline, modelo) con los pliegues de 'pliegues_estratificados'.

    'muestras_evaluacion' permite evaluar en otras versiones de las imágenes de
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
        for id_imagen in pliegue.entrenamiento:
            entrenamiento.append(muestras[id_imagen])
        ajustar(pipeline_pliegue, modelo_pliegue, entrenamiento)

        filas_pliegue = []
        for id_imagen in pliegue.validacion:
            muestra = muestras_evaluacion[id_imagen]
            prediccion, puntuacion, segundos = predecir(pipeline_pliegue, modelo_pliegue, muestra)
            tiempos.append(segundos)
            fila = {"pliegue": numero_pliegue, "id_imagen": id_imagen, "variedad": muestra.variedad,
                    "tiempo_s": segundos}
            fila.update(metricas_pixel(muestra.mascara_original, prediccion))
            filas_pliegue.append(fila)
            if con_curvas:
                manzana, fondo = histogramas_puntuacion(puntuacion, muestra.mascara_original)
                histograma_manzana += manzana
                histograma_fondo += fondo
                if muestra.variedad not in histogramas_variedad:
                    histogramas_variedad[muestra.variedad] = [np.zeros(256, np.int64), np.zeros(256, np.int64)]
                histogramas_variedad[muestra.variedad][0] += manzana
                histogramas_variedad[muestra.variedad][1] += fondo

        metricas_pliegue = metricas_de_confusion(sumar_conteos(filas_pliegue))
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
        if len(filas_variedad) > 0:
            resultado.resumen["f1_" + variedad] = metricas_de_confusion(sumar_conteos(filas_variedad))["f1"]
    resultado.resumen["tiempo_medio_s"] = float(np.mean(tiempos))

    if con_curvas:
        resultado.curvas = curvas_desde_histogramas(histograma_manzana, histograma_fondo)
        resultado.resumen["roc_auc"] = resultado.curvas["roc_auc"]
        resultado.resumen["pr_auc"] = resultado.curvas["average_precision"]
        for variedad in histogramas_variedad:
            manzana = histogramas_variedad[variedad][0]
            fondo = histogramas_variedad[variedad][1]
            resultado.resumen["pr_auc_" + variedad] = curvas_desde_histogramas(manzana, fondo)["average_precision"]
    return resultado
