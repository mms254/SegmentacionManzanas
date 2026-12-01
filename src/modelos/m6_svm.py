"""M6: máquina de vectores soporte (SVM) por píxel, con `cv2.ml.SVM`.

Es un modelo **supervisado por píxel**: el muestreo, las características
(color + gris + textura LBP + Sobel, estandarizadas), la calibración del umbral
y el mapa de puntuación los hace `ModeloPorPixel` (src/modelos/por_pixel.py).

Cómo funciona
-------------
- `entrenar`: SVM de clasificación (`C_SVC`) con núcleo RBF (o lineal). Busca el
  hiperplano que separa manzana y fondo con el mayor margen; con el núcleo RBF
  ese hiperplano está en un espacio de dimensión alta, así que la frontera en
  el espacio de características puede ser curva. `C` penaliza los errores de
  entrenamiento (C grande = ajusta más, riesgo de sobreajuste) y `gamma` fija
  el alcance de cada vector soporte (gamma grande = fronteras muy locales).
- `probabilidad`: la SVM da la **distancia con signo al hiperplano**
  (`RAW_OUTPUT`), no una probabilidad. Se pasa por una sigmoide
  p = 1 / (1 + exp(−d)): d = 0 (en la frontera) → 0,5; d grande → 1. Es una
  transformación monótona, así que no cambia las curvas ROC/PR y el umbral de
  decisión lo recalibra `ModeloPorPixel` de todos modos.

Signo de la salida cruda
------------------------
OpenCV ordena las etiquetas y la salida cruda es **positiva para la clase
con la etiqueta menor** (el fondo, 0), al revés de lo que se esperaría. Para
no depender de ese detalle, tras entrenar se comprueba con las propias
muestras de entrenamiento qué signo corresponde a «manzana» y se guarda en
`self.signo`.

Hiperparámetros (ESQUEMA_PROYECTO.md, M6)
-----------------------------------------
- `nucleo`: "rbf" o "lineal". Con "lineal", `gamma` no se usa y Optuna no lo
  propone (ver `espacio_busqueda`).
- `C`, `gamma`: escala logarítmica.
- Pesos de clase: no hacen falta, porque el muestreo ya toma el mismo número
  de píxeles de manzana que de fondo.
- Heredados: ventanas y `usar_textura`, umbral.

Coste
-----
El entrenamiento de una SVM crece más que linealmente con el nº de muestras
(≈ N²) y la predicción con el nº de vectores soporte, así que por defecto se
usan 100 píxeles por clase y por imagen (≈ 16 000 muestras con 80 imágenes) y
`paso_prediccion` = 3.
"""

from __future__ import annotations

from typing import Any

import cv2
import numpy as np

from src.modelos.por_pixel import PARAMS_COMUNES, RANGOS_COMUNES, ModeloPorPixel, combinar
from src.preprocesado import postprocesado
from src.preprocesado.pipelines import sugerir

NUCLEOS = ("rbf", "lineal")
TAMANO_BLOQUE = 20000        # píxeles que se puntúan a la vez
MUESTRA_SIGNO = 4000         # muestras de entrenamiento para comprobar el signo


class SVM(ModeloPorPixel):
    nombre = "M6_svm"
    params_por_defecto = combinar(PARAMS_COMUNES, {
        "nucleo": "rbf",
        "C": 1.0,
        "gamma": 0.1,
        "pixeles_por_clase": 100,
        "paso_prediccion": 3,
    })
    rangos = combinar(RANGOS_COMUNES, {
        "nucleo": ("cat", NUCLEOS),
        "C": ("float", 0.1, 100.0, True),
        "gamma": ("float", 0.01, 1.0, True),
    })

    def __init__(self, params: dict | None = None, post_params: dict | None = None):
        super().__init__(params, post_params)
        self.svm = None
        self.signo = 1.0

    @classmethod
    def espacio_busqueda(cls, trial: Any) -> tuple[dict, dict]:
        """Búsqueda condicional: con el núcleo lineal no se propone `gamma`."""
        params = {}
        for clave, rango in cls.rangos.items():
            if clave == "gamma" and params.get("nucleo") == "lineal":
                continue
            params[clave] = sugerir(trial, "modelo_" + clave, rango)
        post_params = {}
        for clave, rango in postprocesado.RANGOS.items():
            post_params[clave] = sugerir(trial, "post_" + clave, rango)
        return params, post_params

    def entrenar(self, x: np.ndarray, y: np.ndarray) -> None:
        x = np.ascontiguousarray(x, dtype=np.float32)
        y = y.astype(np.int32)
        self.svm = cv2.ml.SVM_create()
        self.svm.setType(cv2.ml.SVM_C_SVC)
        if self.params["nucleo"] == "lineal":
            self.svm.setKernel(cv2.ml.SVM_LINEAR)
        else:
            self.svm.setKernel(cv2.ml.SVM_RBF)
        self.svm.setC(float(self.params["C"]))
        self.svm.setGamma(float(self.params["gamma"]))
        self.svm.setTermCriteria((cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 2000, 1e-3))
        self.svm.train(x, cv2.ml.ROW_SAMPLE, y)

        # Signo de la salida cruda: positivo debe significar «manzana»
        indices = np.linspace(0, len(x) - 1, min(MUESTRA_SIGNO, len(x))).astype(int)
        _, crudo = self.svm.predict(x[indices], flags=cv2.ml.STAT_MODEL_RAW_OUTPUT)
        crudo = crudo.ravel()
        etiquetas = y[indices]
        if crudo[etiquetas == 1].mean() >= crudo[etiquetas == 0].mean():
            self.signo = 1.0
        else:
            self.signo = -1.0

    def distancia(self, x: np.ndarray) -> np.ndarray:
        """Distancia con signo al hiperplano (positiva = manzana)."""
        resultado = np.empty(len(x), dtype=np.float32)
        for inicio in range(0, len(x), TAMANO_BLOQUE):
            bloque = np.ascontiguousarray(x[inicio:inicio + TAMANO_BLOQUE], dtype=np.float32)
            _, crudo = self.svm.predict(bloque, flags=cv2.ml.STAT_MODEL_RAW_OUTPUT)
            resultado[inicio:inicio + len(bloque)] = self.signo * crudo.ravel()
        return resultado

    def probabilidad(self, x: np.ndarray) -> np.ndarray:
        if self.svm is None:
            raise RuntimeError(f"{self.nombre}: llama a fit() antes de predecir.")
        distancia = np.clip(self.distancia(x), -30.0, 30.0)
        return (1.0 / (1.0 + np.exp(-distancia))).astype(np.float32)
