"""Curvas ROC y Precision-Recall a partir de mapas de puntuación uint8.

Como la puntuación solo toma 256 valores, basta con el histograma de
puntuaciones de los píxeles de manzana y el de los de fondo para obtener las
curvas exactas de millones de píxeles sin ordenarlos.
"""

import numpy as np


def histogramas_puntuacion(puntuacion, verdad, niveles=256):
    """Histogramas de puntuación de los píxeles de manzana y de los de fondo."""
    puntuacion = np.asarray(puntuacion).reshape(-1).astype(np.int64)
    verdad = np.asarray(verdad, dtype=bool).reshape(-1)
    if len(puntuacion) != len(verdad):
        raise ValueError("La puntuación y la máscara deben tener el mismo tamaño.")
    if len(puntuacion) > 0 and (puntuacion.min() < 0 or puntuacion.max() >= niveles):
        raise ValueError(f"La puntuación debe estar entre 0 y {niveles - 1}.")
    manzana = np.bincount(puntuacion[verdad], minlength=niveles).astype(np.int64)
    fondo = np.bincount(puntuacion[~verdad], minlength=niveles).astype(np.int64)
    return manzana, fondo


def curvas_desde_histogramas(histograma_manzana, histograma_fondo):
    """ROC, PR, ROC-AUC (trapecios), average precision y umbral de mejor F1.

    El umbral t recorre los niveles de mayor a menor y se predice manzana si
    puntuación ≥ t. Los píxeles con la misma puntuación se tratan juntos.
    """
    manzana = np.asarray(histograma_manzana, dtype=np.float64)
    fondo = np.asarray(histograma_fondo, dtype=np.float64)
    total_manzana = manzana.sum()
    total_fondo = fondo.sum()
    if total_manzana == 0 or total_fondo == 0:
        raise ValueError("Se necesitan píxeles de manzana y de fondo.")

    # Recorriendo los niveles de mayor a menor, los acumulados son TP y FP
    tp = np.cumsum(manzana[::-1])
    fp = np.cumsum(fondo[::-1])
    tpr = np.concatenate(([0.0], tp / total_manzana))
    fpr = np.concatenate(([0.0], fp / total_fondo))
    predichos = tp + fp
    precision = np.divide(tp, predichos, out=np.ones_like(tp), where=predichos > 0)
    recall = tpr[1:]

    roc_auc = float(np.trapezoid(tpr, fpr))
    average_precision = float(np.sum(np.diff(tpr) * precision))
    suma = precision + recall
    f1 = np.divide(2 * precision * recall, suma, out=np.zeros_like(precision), where=suma > 0)
    mejor = int(np.argmax(f1))
    umbrales = np.arange(len(manzana))[::-1]
    return {
        "fpr": fpr,
        "tpr": tpr,
        "precision": precision,
        "recall": recall,
        "umbrales": umbrales,
        "roc_auc": roc_auc,
        "average_precision": average_precision,
        "prevalencia": float(total_manzana / (total_manzana + total_fondo)),
        "mejor_f1": float(f1[mejor]),
        "umbral_mejor_f1": int(umbrales[mejor]),
    }
