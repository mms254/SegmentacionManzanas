"""M4: segmentación por Mean Shift (`cv2.pyrMeanShiftFiltering`), por imagen.

Es un modelo **por imagen**, como M2 (K-means): cada imagen se segmenta en
regiones sin usar etiquetas. Solo el umbral "calibrado" usa las máscaras de
train, igual que el método "calibrado" de M1.

Cómo funciona
-------------
1. Mean Shift (Comaniciu y Meer, 2002) sobre `imagen.color` (RGB en
   P0, Lab en P7). Cada píxel es un punto (x, y, c1, c2, c3) y se desplaza
   repetidamente hacia la media de los puntos que tiene a menos de
   `radio_espacial` píxeles en la imagen y a menos de `radio_color` en color,
   hasta llegar a un máximo local de densidad (una *moda*). A diferencia de
   K-means, no hay que fijar el número de grupos y respeta la proximidad
   espacial. `niveles` > 0 usa una pirámide gaussiana para ir más rápido.
2. Regiones: los píxeles que terminan en la misma moda (mismo color filtrado)
   forman una región. Se agrupan por color sin exigir que sean contiguos, que
   es la definición de agrupamiento de Mean Shift: píxeles de la misma moda.
3. Puntuación de cada región: la media de `imagen.gris` de sus píxeles (gris
   estándar en P0, gris de manzana en P7). Todos los píxeles de una región
   reciben la misma puntuación, así que el mapa es una versión "por regiones"
   del gris: menos ruido y bordes que siguen a los objetos.
4. Máscara: puntuación ≥ umbral. Métodos:
   - "calibrado" (por defecto): umbral con mejor F1 en train, medido sobre la
     puntuación por regiones de `imagenes_calibracion` imágenes de train
     (Mean Shift es lento y no hace falta usar las 80).
   - "otsu": umbral de Otsu del mapa de puntuación de cada imagen (sin
     etiquetas, pero falla con ≈ 4 % de manzana, como en M1).
   - "fijo": `umbral_fijo`.
   `offset` desplaza el umbral en los tres casos.

Coste
-----
Mean Shift es el paso caro (crece con `radio_espacial`² y con `radio_color`).
A escala 0,5 una manzana tiene r ≈ 6 px, por eso los radios espaciales se
mantienen entre 3 y 12 px. En un pliegue de prueba (E2), radio_espacial = 5
dio el mismo F1 que 8 (0,694 frente a 0,687) en un tercio del tiempo, y
calibrar con 10 imágenes en vez de 20 tampoco cambió el F1; por eso son los
valores por defecto.
"""

from __future__ import annotations

from typing import Any

import cv2
import numpy as np

from src.metricas.curvas import curves_from_histograms, score_histograms
from src.modelos.base import ModeloBase
from src.preprocesado import postprocesado
from src.preprocesado.pipelines import sugerir

METODOS_UMBRAL = ("calibrado", "otsu", "fijo")


def filtrar_mean_shift(color: np.ndarray, radio_espacial: float, radio_color: float, niveles: int) -> np.ndarray:
    """Imagen en la que cada píxel tiene el color de la moda a la que converge."""
    color = np.ascontiguousarray(color, dtype=np.uint8)
    criterio = (cv2.TERM_CRITERIA_MAX_ITER + cv2.TERM_CRITERIA_EPS, 5, 1)
    return cv2.pyrMeanShiftFiltering(color, float(radio_espacial), float(radio_color),
                                     maxLevel=int(niveles), termcrit=criterio)


def etiquetar_regiones(filtrada: np.ndarray) -> np.ndarray:
    """Etiqueta (0…R−1) de cada píxel: mismo color filtrado = misma región."""
    canales = filtrada.reshape(-1, 3).astype(np.int32)
    codigo = canales[:, 0] * 65536 + canales[:, 1] * 256 + canales[:, 2]
    _, etiquetas = np.unique(codigo, return_inverse=True)
    return etiquetas.ravel()


def media_por_region(valores: np.ndarray, etiquetas: np.ndarray) -> np.ndarray:
    """Media de `valores` (aplanados) dentro de cada región."""
    suma = np.bincount(etiquetas, weights=valores.ravel().astype(np.float64))
    cuenta = np.bincount(etiquetas)
    cuenta[cuenta == 0] = 1
    return suma / cuenta


class MeanShift(ModeloBase):
    nombre = "M4_meanshift"
    params_por_defecto: dict[str, Any] = {
        "radio_espacial": 5,
        "radio_color": 16,
        "niveles": 1,
        "metodo_umbral": "calibrado",
        "offset": 0.0,
        "umbral_fijo": 160,
        "imagenes_calibracion": 10,
    }
    rangos = {
        "radio_espacial": ("int", 3, 12, 1),
        "radio_color": ("int", 5, 40, 1),
        "niveles": ("int", 0, 2, 1),
        "metodo_umbral": ("cat", METODOS_UMBRAL),
        "offset": ("float", -30.0, 30.0, False),
        "umbral_fijo": ("int", 60, 250, 1),
    }
    # Primer intento de Optuna: radios por defecto y umbral calibrado sin desplazar
    params_iniciales_optuna = {
        "radio_espacial": 5,
        "radio_color": 16,
        "niveles": 1,
        "metodo_umbral": "calibrado",
        "offset": 0.0,
    }

    def __init__(self, params: dict | None = None, post_params: dict | None = None):
        super().__init__(params, post_params)
        self.umbral_calibrado = None
        self.ultima_imagen = None
        self.ultimo_mapa = None

    @classmethod
    def espacio_busqueda(cls, trial) -> tuple[dict, dict]:
        """Búsqueda condicional: `umbral_fijo` solo se propone con el método "fijo"."""
        params = {}
        for clave in ("radio_espacial", "radio_color", "niveles", "metodo_umbral", "offset"):
            params[clave] = sugerir(trial, "modelo_" + clave, cls.rangos[clave])
        if params["metodo_umbral"] == "fijo":
            params["umbral_fijo"] = sugerir(trial, "modelo_umbral_fijo", cls.rangos["umbral_fijo"])
        post_params = {}
        for clave, rango in postprocesado.RANGOS.items():
            post_params[clave] = sugerir(trial, "post_" + clave, rango)
        return params, post_params

    # --- puntuación -------------------------------------------------------------
    def calcular_mapa(self, imagen) -> np.ndarray:
        """Mapa uint8: gris medio de la región de Mean Shift de cada píxel."""
        alto, ancho = imagen.gris.shape
        filtrada = filtrar_mean_shift(imagen.color, self.params["radio_espacial"],
                                      self.params["radio_color"], self.params["niveles"])
        etiquetas = etiquetar_regiones(filtrada)
        medias = media_por_region(imagen.gris, etiquetas)
        mapa = np.clip(np.round(medias[etiquetas]), 0, 255).astype(np.uint8)
        return mapa.reshape(alto, ancho)

    def score_map(self, imagen) -> np.ndarray:
        # predict y la evaluación piden el mapa de la misma imagen: se guarda el último
        if imagen is self.ultima_imagen:
            return self.ultimo_mapa
        mapa = self.calcular_mapa(imagen)
        self.ultima_imagen = imagen
        self.ultimo_mapa = mapa
        return mapa

    # --- umbral -----------------------------------------------------------------
    def fit(self, imagenes, mascaras) -> "MeanShift":
        """Solo el método "calibrado" aprende: el umbral con mejor F1 en train."""
        self.ultima_imagen = None
        if self.params["metodo_umbral"] != "calibrado":
            return self
        total = len(imagenes)
        cuantas = min(int(self.params["imagenes_calibracion"]), total)
        # Imágenes repartidas por todo el conjunto (no solo las primeras, que son amarillas)
        posiciones = np.linspace(0, total - 1, cuantas).round().astype(int)
        total_manzana = np.zeros(256, dtype=np.int64)
        total_fondo = np.zeros(256, dtype=np.int64)
        for posicion in np.unique(posiciones):
            mapa = self.calcular_mapa(imagenes[posicion])
            histograma_manzana, histograma_fondo = score_histograms(mapa, mascaras[posicion])
            total_manzana += histograma_manzana
            total_fondo += histograma_fondo
        # best_f1_threshold: se predice manzana con puntuación ≥ t
        self.umbral_calibrado = curves_from_histograms(total_manzana, total_fondo)["best_f1_threshold"]
        return self

    def umbral(self, mapa: np.ndarray) -> float:
        metodo = self.params["metodo_umbral"]
        offset = float(self.params["offset"])
        if metodo == "calibrado":
            if self.umbral_calibrado is None:
                raise RuntimeError(f"{self.nombre}: el método calibrado necesita fit() antes de predecir.")
            return self.umbral_calibrado + offset
        if metodo == "otsu":
            umbral_otsu, _ = cv2.threshold(mapa, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
            return float(umbral_otsu) + 1 + offset     # Otsu separa con > T; aquí se usa ≥
        if metodo == "fijo":
            return float(self.params["umbral_fijo"]) + offset
        raise ValueError(f"Método de umbral desconocido: {metodo}")

    def mascara_cruda(self, imagen) -> np.ndarray:
        mapa = self.score_map(imagen)
        return mapa.astype(np.float64) >= self.umbral(mapa)
