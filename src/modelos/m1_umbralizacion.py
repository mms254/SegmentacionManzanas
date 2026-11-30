"""M1: umbralización sobre un canal.

Trabaja sobre `ImagenProcesada.gris`: el gris estándar en P0–P4 y el "gris de
manzana" en P5–P6. La manzana es la clase clara (por encima del umbral).

Métodos:
- "calibrado": umbral global aprendido en train, el que da el mejor F1 con los
  píxeles de entrenamiento (único método supervisado).
- "fijo": umbral global dado a mano, `umbral_fijo`.
- "otsu": umbral global que maximiza la varianza entre clases (Otsu, 1979).
- "iterativo": umbral global iterativo, T = (μ_bajo + μ_alto)/2 hasta converger.
- "multiotsu": Otsu con tres clases; la manzana es la clase más clara.
- "adaptativo": umbral local = media de la ventana + offset.
- "niblack": T = m + k·s en la ventana.
- "sauvola": T = m·(1 + k·(s/R − 1)), R = 128 (Sauvola y Pietikäinen, 2000).

`offset` desplaza el umbral (en niveles de gris).
"""

from __future__ import annotations

from typing import Any

import cv2
import numpy as np

from src.metricas.curvas import curves_from_histograms, score_histograms
from src.modelos.base import ModeloBase
from src.preprocesado import postprocesado
from src.preprocesado.pipelines import ImagenProcesada, sugerir

METODOS = ("calibrado", "fijo", "otsu", "iterativo", "multiotsu", "adaptativo", "niblack", "sauvola")


def umbral_otsu(gris: np.ndarray) -> float:
    umbral, _ = cv2.threshold(gris, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    return float(umbral)


def umbral_iterativo(gris: np.ndarray, tolerancia: float = 0.5, max_iteraciones: int = 100) -> float:
    histograma = np.bincount(gris.ravel(), minlength=256).astype(np.float64)
    niveles = np.arange(256, dtype=np.float64)
    umbral = np.sum(histograma * niveles) / np.sum(histograma)
    for _ in range(max_iteraciones):
        bajo = niveles <= umbral
        alto = ~bajo
        if histograma[bajo].sum() == 0 or histograma[alto].sum() == 0:
            break
        media_baja = np.sum(histograma[bajo] * niveles[bajo]) / histograma[bajo].sum()
        media_alta = np.sum(histograma[alto] * niveles[alto]) / histograma[alto].sum()
        nuevo = (media_baja + media_alta) / 2
        if abs(nuevo - umbral) < tolerancia:
            return float(nuevo)
        umbral = nuevo
    return float(umbral)


def umbrales_multiotsu(gris: np.ndarray) -> tuple[int, int]:
    """Dos umbrales t1 < t2 (tres clases) que maximizan la varianza entre clases.

    Con las sumas acumuladas del histograma, el peso (w) y la suma de niveles (m)
    de cada clase se obtienen restando. Maximizar la varianza entre clases
    equivale a maximizar Σ m_i² / w_i.
    """
    probabilidad = np.bincount(gris.ravel(), minlength=256).astype(np.float64)
    probabilidad = probabilidad / probabilidad.sum()
    niveles = np.arange(256, dtype=np.float64)
    peso_acumulado = np.concatenate(([0.0], np.cumsum(probabilidad)))              # P(nivel < t)
    suma_acumulada = np.concatenate(([0.0], np.cumsum(probabilidad * niveles)))

    mejor = -1.0
    mejores_umbrales = (1, 2)
    for t1 in range(1, 255):
        t2 = np.arange(t1 + 1, 256)
        w0 = peso_acumulado[t1]
        w1 = peso_acumulado[t2] - peso_acumulado[t1]
        w2 = 1.0 - peso_acumulado[t2]
        m0 = suma_acumulada[t1]
        m1 = suma_acumulada[t2] - suma_acumulada[t1]
        m2 = suma_acumulada[256] - suma_acumulada[t2]
        if w0 == 0:
            continue
        validos = (w1 > 0) & (w2 > 0)
        if not validos.any():
            continue
        criterio = m0 ** 2 / w0 + m1[validos] ** 2 / w1[validos] + m2[validos] ** 2 / w2[validos]
        posicion = int(np.argmax(criterio))
        if criterio[posicion] > mejor:
            mejor = criterio[posicion]
            mejores_umbrales = (t1, int(t2[validos][posicion]))
    return mejores_umbrales


def media_y_desviacion_local(gris: np.ndarray, ventana: int) -> tuple[np.ndarray, np.ndarray]:
    datos = gris.astype(np.float64)
    media = cv2.boxFilter(datos, -1, (ventana, ventana), borderType=cv2.BORDER_REFLECT)
    media_cuadrados = cv2.boxFilter(datos * datos, -1, (ventana, ventana), borderType=cv2.BORDER_REFLECT)
    varianza = np.maximum(media_cuadrados - media * media, 0.0)
    return media, np.sqrt(varianza)


class Umbralizacion(ModeloBase):
    nombre = "M1_umbralizacion"
    params_por_defecto: dict[str, Any] = {
        "metodo": "otsu",
        "offset": 0.0,
        "ventana": 51,
        "k": 0.2,
        "umbral_fijo": 128,
    }
    # Primer intento de Optuna: el umbral calibrado, la mejor configuración del notebook de preprocesado
    params_iniciales_optuna = {"metodo": "calibrado", "offset": 0.0}
    rangos = {
        "metodo": ("cat", METODOS),
        "offset": ("float", -40.0, 40.0, False),
        "ventana": ("int", 15, 151, 4),
        "k": ("float", -0.5, 0.8, False),
        "umbral_fijo": ("int", 60, 250, 1),
    }

    def __init__(self, params: dict | None = None, post_params: dict | None = None):
        super().__init__(params, post_params)
        self.umbral_calibrado = None

    @classmethod
    def espacio_busqueda(cls, trial) -> tuple[dict, dict]:
        """Búsqueda condicional: cada método solo propone los parámetros que usa.

        Así Optuna no gasta intentos variando parámetros que no influyen (por
        ejemplo, la ventana con un umbral global).
        """
        metodo = sugerir(trial, "modelo_metodo", cls.rangos["metodo"])
        params = {"metodo": metodo, "offset": sugerir(trial, "modelo_offset", cls.rangos["offset"])}
        if metodo == "fijo":
            params["umbral_fijo"] = sugerir(trial, "modelo_umbral_fijo", cls.rangos["umbral_fijo"])
        if metodo in ("adaptativo", "niblack", "sauvola"):
            params["ventana"] = sugerir(trial, "modelo_ventana", cls.rangos["ventana"])
        if metodo in ("niblack", "sauvola"):
            params["k"] = sugerir(trial, "modelo_k", cls.rangos["k"])
        post_params = {}
        for clave, rango in postprocesado.RANGOS.items():
            post_params[clave] = sugerir(trial, "post_" + clave, rango)
        return params, post_params

    def fit(self, imagenes, mascaras) -> "Umbralizacion":
        """Solo el método "calibrado" aprende: el umbral con mejor F1 en train."""
        if self.params["metodo"] == "calibrado":
            total_manzana = np.zeros(256, dtype=np.int64)
            total_fondo = np.zeros(256, dtype=np.int64)
            for imagen, mascara in zip(imagenes, mascaras):
                histograma_manzana, histograma_fondo = score_histograms(imagen.gris, mascara)
                total_manzana += histograma_manzana
                total_fondo += histograma_fondo
            # best_f1_threshold predice manzana con gris ≥ t; aquí se usa gris > umbral
            self.umbral_calibrado = curves_from_histograms(total_manzana, total_fondo)["best_f1_threshold"] - 1
        return self

    def score_map(self, imagen: ImagenProcesada) -> np.ndarray:
        return imagen.gris

    def umbral(self, gris: np.ndarray):
        metodo = self.params["metodo"]
        offset = float(self.params["offset"])
        if metodo == "calibrado":
            if self.umbral_calibrado is None:
                raise RuntimeError("El método calibrado necesita fit() antes de predecir.")
            return self.umbral_calibrado + offset
        if metodo == "fijo":
            return float(self.params["umbral_fijo"]) + offset
        if metodo == "otsu":
            return umbral_otsu(gris) + offset
        if metodo == "iterativo":
            return umbral_iterativo(gris) + offset
        if metodo == "multiotsu":
            _, umbral_alto = umbrales_multiotsu(gris)
            return umbral_alto - 1 + offset          # clase alta: nivel ≥ t2

        ventana = int(self.params["ventana"])
        if ventana % 2 == 0:
            ventana = ventana + 1
        media, desviacion = media_y_desviacion_local(gris, ventana)
        k = float(self.params["k"])
        if metodo == "adaptativo":
            return media + offset
        if metodo == "niblack":
            return media + k * desviacion + offset
        if metodo == "sauvola":
            return media * (1.0 + k * (desviacion / 128.0 - 1.0)) + offset
        raise ValueError(f"Método de umbralización desconocido: {metodo}")

    def mascara_cruda(self, imagen: ImagenProcesada) -> np.ndarray:
        gris = imagen.gris
        return gris.astype(np.float64) > self.umbral(gris)
