"""Métricas a nivel de píxel a partir de la matriz de confusión."""

import math

import numpy as np


def contar_confusion(verdad, prediccion):
    """Verdaderos y falsos positivos y negativos de dos máscaras booleanas."""
    verdad = np.asarray(verdad, dtype=bool)
    prediccion = np.asarray(prediccion, dtype=bool)
    if verdad.shape != prediccion.shape:
        raise ValueError(f"Formas distintas: {verdad.shape} y {prediccion.shape}")
    return {
        "tp": int(np.count_nonzero(verdad & prediccion)),
        "fp": int(np.count_nonzero(~verdad & prediccion)),
        "tn": int(np.count_nonzero(~verdad & ~prediccion)),
        "fn": int(np.count_nonzero(verdad & ~prediccion)),
    }


def sumar_conteos(filas):
    """Suma las matrices de confusión de varias imágenes."""
    total = {"tp": 0, "fp": 0, "tn": 0, "fn": 0}
    for fila in filas:
        for clave in total:
            total[clave] += fila[clave]
    return total


def dividir(numerador, denominador):
    if denominador == 0:
        return 0.0
    return numerador / denominador


def metricas_de_confusion(conteo):
    """Todas las métricas a partir de una matriz de confusión (tp, fp, tn, fn)."""
    tp = conteo["tp"]
    fp = conteo["fp"]
    tn = conteo["tn"]
    fn = conteo["fn"]
    total = tp + fp + tn + fn
    accuracy = (tp + tn) / total
    precision = dividir(tp, tp + fp)
    recall = dividir(tp, tp + fn)
    especificidad = dividir(tn, tn + fp)
    f1 = dividir(2 * tp, 2 * tp + fp + fn)
    mcc = dividir(tp * tn - fp * fn, math.sqrt(float(tp + fp) * (tp + fn) * (tn + fp) * (tn + fn)))
    # Kappa de Cohen: acuerdo observado frente al esperado por azar
    acuerdo_azar = ((tp + fp) * (tp + fn) + (fn + tn) * (fp + tn)) / (total * total)
    kappa = dividir(accuracy - acuerdo_azar, 1 - acuerdo_azar)
    return {
        "accuracy": accuracy,
        "precision": precision,
        "recall": recall,
        "specificity": especificidad,
        "fpr": 1.0 - especificidad,
        "f1": f1,
        "dice": f1,
        "iou": dividir(tp, tp + fp + fn),
        "mcc": mcc,
        "balanced_accuracy": (recall + especificidad) / 2,
        "cohen_kappa": kappa,
    }


def metricas_pixel(verdad, prediccion):
    """Matriz de confusión y métricas de una predicción."""
    conteo = contar_confusion(verdad, prediccion)
    resultado = dict(conteo)
    resultado.update(metricas_de_confusion(conteo))
    return resultado
