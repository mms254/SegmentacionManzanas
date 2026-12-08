"""Base común de los modelos supervisados por píxel (M3 GMM, M5 KNN, M6 SVM, M7 Random Forest).

Se encarga de todo lo que comparten:

1. `fit`: muestrea los píxeles de entrenamiento (`pixeles_por_clase` de cada
   clase y de cada imagen), calcula su vector de características
   (src/caracteristicas/vector.py), lo estandariza y llama a `entrenar(x, y)`.
2. `score_map`: calcula las características de todos los píxeles, llama a
   `probabilidad(x)` y lo convierte en un mapa uint8 0-255.
3. `mascara_cruda`: probabilidad >= umbral.

Umbral. El modelo se entrena con tantos píxeles de manzana como de fondo,
pero en la imagen solo hay ≈ 4 % de manzana, así que con un umbral de 0,5
marca demasiado. Si `calibrar_umbral` es True (por defecto), tras entrenar se
predice una muestra uniforme de píxeles de entrenamiento (con la proporción
real de manzana) y se elige el umbral con mejor F1, como el método "calibrado"
de M1. Si es False, se usa `umbral`.

Coste. Predecir los ≈ 230 000 píxeles de cada imagen puede ser lento (KNN).
Con `paso_prediccion` = s > 1 se predice uno de cada s píxeles en cada eje y el
mapa de probabilidad se amplía con interpolación bilineal.

Cada modelo concreto solo implementa `entrenar(x, y)` y `probabilidad(x)`
(un valor entre 0 y 1 por fila de x, mayor = más manzana), y añade sus propios
parámetros a `PARAMS_COMUNES` y `RANGOS_COMUNES`.
"""

import cv2
import numpy as np

from config import RANDOM_SEED
from src.caracteristicas import vector
from src.metricas.curvas import curvas_desde_histogramas, histogramas_puntuacion
from src.modelos.base import ModeloBase

PARAMS_COMUNES = dict(vector.PARAMS_POR_DEFECTO)
PARAMS_COMUNES.update({
    "pixeles_por_clase": 300,       # por clase y por imagen de entrenamiento
    "calibrar_umbral": True,
    "umbral": 0.5,                  # solo si calibrar_umbral es False
    "paso_prediccion": 1,
})
RANGOS_COMUNES = dict(vector.RANGOS)
RANGOS_COMUNES.update({
    "calibrar_umbral": ("cat", (True, False)),
    "umbral": ("float", 0.2, 0.95, False),
})
PIXELES_CALIBRACION = 1000          # píxeles uniformes por imagen para calibrar el umbral


class ModeloPorPixel(ModeloBase):
    nombre = "por_pixel"
    params_por_defecto = PARAMS_COMUNES
    rangos = RANGOS_COMUNES

    def __init__(self, params=None, post_params=None):
        super().__init__(params, post_params)
        self.extractor = None
        self.umbral_calibrado = None

    # --- lo que implementa cada modelo -----------------------------------------
    def entrenar(self, x, y):
        raise NotImplementedError

    def probabilidad(self, x):
        raise NotImplementedError

    # --- común ------------------------------------------------------------------
    def fit(self, imagenes, mascaras):
        """Muestrea píxeles, calcula y estandariza sus características, entrena y calibra el umbral."""
        generador = np.random.default_rng(RANDOM_SEED)
        indices = vector.muestrear_pixeles(mascaras, int(self.params["pixeles_por_clase"]), generador)
        params_caracteristicas = {}
        for clave in vector.PARAMS_POR_DEFECTO:
            params_caracteristicas[clave] = self.params[clave]
        self.extractor = vector.ExtractorCaracteristicas(params_caracteristicas)
        x, y = self.extractor.ajustar(imagenes, mascaras, indices)
        self.entrenar(x, y)
        if self.params["calibrar_umbral"]:
            self.calibrar(imagenes, mascaras, generador)
        return self

    def calibrar(self, imagenes, mascaras, generador):
        """Umbral con mejor F1 en una muestra uniforme de píxeles de entrenamiento."""
        total_manzana = np.zeros(256, dtype=np.int64)
        total_fondo = np.zeros(256, dtype=np.int64)
        for imagen, mascara in zip(imagenes, mascaras):
            plana = np.asarray(mascara, dtype=bool).ravel()
            indices = generador.choice(len(plana), PIXELES_CALIBRACION, replace=False)
            probabilidades = self.probabilidad(self.extractor.transform(imagen)[indices])
            niveles = np.clip(np.round(probabilidades * 255.0), 0, 255).astype(np.uint8)
            histograma_manzana, histograma_fondo = histogramas_puntuacion(niveles, plana[indices])
            total_manzana += histograma_manzana
            total_fondo += histograma_fondo
        self.umbral_calibrado = curvas_desde_histogramas(total_manzana, total_fondo)["umbral_mejor_f1"] / 255.0

    def score_map(self, imagen):
        """Probabilidad de manzana de cada píxel, como mapa uint8 0–255."""
        if self.extractor is None:
            raise RuntimeError(f"{self.nombre}: llama a fit() antes de predecir.")
        alto, ancho = imagen.gris.shape
        x = self.extractor.transform(imagen)
        paso = int(self.params["paso_prediccion"])
        if paso <= 1:
            probabilidades = self.probabilidad(x).reshape(alto, ancho)
        else:
            # Se predicen los píxeles de una rejilla con separación `paso` y el resto se interpola
            filas = np.arange(0, alto, paso)
            columnas = np.arange(0, ancho, paso)
            indices = (filas[:, None] * ancho + columnas[None, :]).ravel()
            rejilla = self.probabilidad(x[indices]).reshape(len(filas), len(columnas)).astype(np.float32)
            probabilidades = cv2.resize(rejilla, (ancho, alto), interpolation=cv2.INTER_LINEAR)
        return np.clip(np.round(probabilidades * 255.0), 0, 255).astype(np.uint8)

    def mascara_cruda(self, mapa):
        umbral = float(self.params["umbral"])
        if self.params["calibrar_umbral"]:
            umbral = self.umbral_calibrado
        return mapa >= umbral * 255.0
