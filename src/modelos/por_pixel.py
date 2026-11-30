"""Base común de los modelos supervisados por píxel (M5 KNN, M6 SVM, M7 Random Forest).

Se encarga de todo lo que comparten:

1. `fit`: muestrea los píxeles de entrenamiento (`pixeles_por_clase` de cada
   clase y de cada imagen), calcula su vector de características
   (src/caracteristicas/vector.py), lo estandariza y llama a `entrenar(x, y)`.
2. `score_map`: calcula las características de todos los píxeles, llama a
   `probabilidad(x)` y lo convierte en un mapa uint8 0–255.
3. `mascara_cruda`: probabilidad ≥ umbral.

**Umbral.** El modelo se entrena con tantos píxeles de manzana como de fondo,
pero en la imagen solo hay ≈ 4 % de manzana, así que con un umbral de 0,5
marca demasiado. Si `calibrar_umbral` es True (por defecto), tras entrenar se
predice una muestra uniforme de píxeles de entrenamiento (con la proporción
real de manzana) y se elige el umbral con mejor F1, como el método "calibrado"
de M1. Si es False, se usa `umbral`.

**Coste.** Predecir los ≈ 230 000 píxeles de cada imagen puede ser lento (KNN).
Con `paso_prediccion` = s > 1 se predice uno de cada s píxeles en cada eje y el
mapa de probabilidad se amplía con interpolación bilineal.

Cada modelo concreto solo implementa:

- `entrenar(x, y)`: x es N×F float32 (estandarizada), y es N int32 (1 manzana, 0 fondo).
- `probabilidad(x)`: para M×F float32, un array de M valores en [0, 1]
  (mayor = más manzana).

y añade sus propios parámetros a `params_por_defecto` y `rangos` con
`combinar(...)`. Los parámetros de las características (ventanas, usar
textura) y el umbral también los puede ajustar Optuna.
"""

from __future__ import annotations

import cv2
import numpy as np

from config import RANDOM_SEED
from src.caracteristicas import vector
from src.metricas.curvas import curves_from_histograms, score_histograms
from src.modelos.base import ModeloBase


def combinar(comunes: dict, propios: dict) -> dict:
    """Une dos diccionarios de parámetros (los propios tienen prioridad)."""
    resultado = dict(comunes)
    resultado.update(propios)
    return resultado


PARAMS_COMUNES = combinar(vector.PARAMS_POR_DEFECTO, {
    "pixeles_por_clase": 300,       # por clase y por imagen de entrenamiento
    "calibrar_umbral": True,
    "umbral": 0.5,                  # solo si calibrar_umbral es False
    "paso_prediccion": 1,
})
RANGOS_COMUNES = combinar(vector.RANGOS, {
    "calibrar_umbral": ("cat", (True, False)),
    "umbral": ("float", 0.2, 0.95, False),
})
PIXELES_CALIBRACION = 1000          # píxeles uniformes por imagen para calibrar el umbral


class ModeloPorPixel(ModeloBase):
    nombre = "por_pixel"
    params_por_defecto = PARAMS_COMUNES
    rangos = RANGOS_COMUNES

    def __init__(self, params: dict | None = None, post_params: dict | None = None):
        super().__init__(params, post_params)
        self.extractor = None
        self.ultima_imagen = None
        self.ultimo_mapa = None
        self.umbral_calibrado = None

    # --- lo que implementa cada modelo -----------------------------------------
    def entrenar(self, x: np.ndarray, y: np.ndarray) -> None:
        raise NotImplementedError

    def probabilidad(self, x: np.ndarray) -> np.ndarray:
        raise NotImplementedError

    # --- común ------------------------------------------------------------------
    def params_caracteristicas(self) -> dict:
        params = {}
        for clave in vector.PARAMS_POR_DEFECTO:
            params[clave] = self.params[clave]
        return params

    def fit(self, imagenes, mascaras) -> "ModeloPorPixel":
        generador = np.random.default_rng(RANDOM_SEED)
        indices = vector.muestrear_pixeles(mascaras, int(self.params["pixeles_por_clase"]), generador)
        self.extractor = vector.ExtractorCaracteristicas(self.params_caracteristicas())
        x, y = self.extractor.ajustar(imagenes, mascaras, indices)
        self.entrenar(x, y)
        self.ultima_imagen = None
        if self.params["calibrar_umbral"]:
            self.calibrar(imagenes, mascaras, generador)
        return self

    def calibrar(self, imagenes, mascaras, generador) -> None:
        """Umbral con mejor F1 en una muestra uniforme de píxeles de entrenamiento."""
        total_manzana = np.zeros(256, dtype=np.int64)
        total_fondo = np.zeros(256, dtype=np.int64)
        for imagen, mascara in zip(imagenes, mascaras):
            plana = np.asarray(mascara, dtype=bool).ravel()
            indices = generador.choice(len(plana), PIXELES_CALIBRACION, replace=False)
            probabilidades = self.probabilidad(self.extractor.transform(imagen)[indices])
            niveles = np.clip(np.round(probabilidades * 255.0), 0, 255).astype(np.uint8)
            histograma_manzana, histograma_fondo = score_histograms(niveles, plana[indices])
            total_manzana += histograma_manzana
            total_fondo += histograma_fondo
        self.umbral_calibrado = curves_from_histograms(total_manzana, total_fondo)["best_f1_threshold"] / 255.0

    def score_map(self, imagen) -> np.ndarray:
        # predict y la evaluación piden el mapa de la misma imagen: se guarda el último
        if imagen is self.ultima_imagen:
            return self.ultimo_mapa
        if self.extractor is None:
            raise RuntimeError(f"{self.nombre}: llama a fit() antes de predecir.")
        alto, ancho = imagen.gris.shape
        x = self.extractor.transform(imagen)
        paso = int(self.params["paso_prediccion"])
        if paso <= 1:
            probabilidades = self.probabilidad(x).reshape(alto, ancho)
        else:
            # Píxeles de una rejilla con separación `paso`; el resto se interpola
            filas = np.arange(0, alto, paso)
            columnas = np.arange(0, ancho, paso)
            indices = (filas[:, None] * ancho + columnas[None, :]).ravel()
            rejilla = self.probabilidad(x[indices]).reshape(len(filas), len(columnas)).astype(np.float32)
            probabilidades = cv2.resize(rejilla, (ancho, alto), interpolation=cv2.INTER_LINEAR)
        mapa = np.clip(np.round(probabilidades * 255.0), 0, 255).astype(np.uint8)
        self.ultima_imagen = imagen
        self.ultimo_mapa = mapa
        return mapa

    def mascara_cruda(self, imagen) -> np.ndarray:
        umbral = float(self.params["umbral"])
        if self.params["calibrar_umbral"]:
            umbral = self.umbral_calibrado
        return self.score_map(imagen) >= umbral * 255.0
