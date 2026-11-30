"""Evaluación de una combinación preprocesado + modelo sobre un split.

Flujo (el mismo para todos los experimentos):

1. Las imágenes se reducen a la escala de trabajo (config.IMAGE_SCALE).
2. Si la configuración de preprocesado aprende algo (retroproyección, P6), se
   ajusta con las imágenes de train; después se ajusta el modelo con train.
3. Para cada imagen evaluada se calculan `score_map` y `predict`, se devuelven
   a la resolución original y se comparan con la máscara ORIGINAL.
4. Métricas: por imagen (media ± desviación), globales (micro: suma de la
   matriz de confusión de todas las imágenes), ROC-AUC y AP con los
   histogramas acumulados, desglose por variedad y tiempo por imagen.

El test solo debe evaluarse una vez por experimento, al final.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Iterable, Sequence

import cv2
import numpy as np

from config import IMAGE_SCALE
from src.datos.loader import DatasetSample
from src.metricas.curvas import curves_from_histograms, score_histograms
from src.metricas.pixel import pixel_metrics
from src.modelos.base import ModeloBase
from src.preprocesado.pipelines import Pipeline

METRICAS_PRINCIPALES = ("f1", "iou", "mcc", "precision", "recall", "balanced_accuracy", "accuracy")


@dataclass(frozen=True)
class Muestra:
    image_id: str
    variedad: str
    imagen: np.ndarray        # RGB a la escala de trabajo
    mascara: np.ndarray       # bool a la escala de trabajo (para entrenar)
    mascara_original: np.ndarray  # bool a resolución original (para evaluar)


def reducir(samples: Iterable[DatasetSample], ids: Sequence[str], escala: float = IMAGE_SCALE) -> list[Muestra]:
    por_id = {s.image_id: s for s in samples}
    muestras = []
    for image_id in ids:
        s = por_id[image_id]
        alto, ancho = s.mask.shape
        tam = (max(1, round(ancho * escala)), max(1, round(alto * escala)))
        if escala == 1:
            imagen, mascara = s.image, s.mask
        else:
            imagen = cv2.resize(s.image, tam, interpolation=cv2.INTER_AREA)
            mascara = cv2.resize(s.mask.astype(np.uint8), tam, interpolation=cv2.INTER_NEAREST) > 0
        muestras.append(Muestra(image_id, s.variety, imagen, mascara, s.mask))
    return muestras


@dataclass
class Resultado:
    filas: list[dict] = field(default_factory=list)       # una por imagen
    resumen: dict = field(default_factory=dict)            # una fila para la tabla
    curvas: dict = field(default_factory=dict)             # ROC/PR globales


def ajustar(pipeline: Pipeline, modelo: ModeloBase, train: Sequence[Muestra]) -> None:
    imagenes = [m.imagen for m in train]
    mascaras = [m.mascara for m in train]
    pipeline.fit(imagenes, mascaras)
    modelo.fit([pipeline.aplicar(img) for img in imagenes], mascaras)


def evaluar(
    pipeline: Pipeline,
    modelo: ModeloBase,
    muestras: Sequence[Muestra],
    con_curvas: bool = True,
) -> Resultado:
    """Evalúa (pipeline ya ajustado, modelo ya ajustado) sobre `muestras`."""
    resultado = Resultado()
    hist_pos = np.zeros(256, dtype=np.int64)
    hist_neg = np.zeros(256, dtype=np.int64)
    hist_variedad: dict[str, list[np.ndarray]] = {}
    tiempos = []
    for m in muestras:
        alto, ancho = m.mascara_original.shape
        inicio = time.perf_counter()
        procesada = pipeline.aplicar(m.imagen)
        prediccion = modelo.predict(procesada)
        tiempos.append(time.perf_counter() - inicio)
        prediccion = cv2.resize(prediccion.astype(np.uint8), (ancho, alto), interpolation=cv2.INTER_NEAREST) > 0
        fila = {"image_id": m.image_id, "variedad": m.variedad, "tiempo_s": tiempos[-1]}
        fila.update(pixel_metrics(m.mascara_original, prediccion))
        resultado.filas.append(fila)
        if con_curvas:
            score = cv2.resize(modelo.score_map(procesada), (ancho, alto), interpolation=cv2.INTER_LINEAR)
            pos, neg = score_histograms(score, m.mascara_original)
            hist_pos += pos
            hist_neg += neg
            acumulado = hist_variedad.setdefault(m.variedad, [np.zeros(256, np.int64), np.zeros(256, np.int64)])
            acumulado[0] += pos
            acumulado[1] += neg

    resultado.resumen = resumir(resultado.filas)
    resultado.resumen["tiempo_medio_s"] = float(np.mean(tiempos))
    if con_curvas:
        curvas = curves_from_histograms(hist_pos, hist_neg)
        resultado.curvas = curvas
        resultado.resumen["roc_auc"] = curvas["roc_auc"]
        resultado.resumen["pr_auc"] = curvas["average_precision"]
        for variedad, (pos, neg) in sorted(hist_variedad.items()):
            if pos.sum() and neg.sum():
                resultado.resumen[f"pr_auc_{variedad}"] = curves_from_histograms(pos, neg)["average_precision"]
    return resultado


def resumir(filas: Sequence[dict]) -> dict:
    """Media ± desviación por imagen, métricas micro y F1 por variedad."""
    resumen: dict = {"n_imagenes": len(filas)}
    for metrica in METRICAS_PRINCIPALES:
        valores = np.array([f[metrica] for f in filas], dtype=np.float64)
        resumen[metrica] = float(valores.mean())
        resumen[f"{metrica}_std"] = float(valores.std(ddof=1)) if len(valores) > 1 else 0.0
    total = {k: sum(f[k] for f in filas) for k in ("tp", "fp", "tn", "fn")}
    tp, fp, fn = total["tp"], total["fp"], total["fn"]
    resumen["f1_micro"] = 2 * tp / (2 * tp + fp + fn) if (2 * tp + fp + fn) else 0.0
    resumen["iou_micro"] = tp / (tp + fp + fn) if (tp + fp + fn) else 0.0
    for variedad in sorted({f["variedad"] for f in filas}):
        valores = [f["f1"] for f in filas if f["variedad"] == variedad]
        resumen[f"f1_{variedad}"] = float(np.mean(valores))
    return resumen
