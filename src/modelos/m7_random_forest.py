"""M7: Random Forest por píxel, con `cv2.ml.RTrees`.

Es un modelo **supervisado por píxel**: el muestreo, las características
(color + gris + textura LBP + Sobel), la calibración del umbral y el mapa de
puntuación los hace `ModeloPorPixel` (src/modelos/por_pixel.py).

Cómo funciona
-------------
- `entrenar`: construye `arboles` árboles de decisión. Cada árbol se entrena
  con una muestra con reemplazo (bootstrap) de los píxeles y, en cada nodo,
  solo considera `variables_nodo` características elegidas al azar; eso
  descorrelaciona los árboles y hace que su voto conjunto sea más estable que
  el de uno solo (Breiman, 2001). `profundidad` y `min_muestras` limitan lo que
  puede memorizar cada árbol.
- `probabilidad`: la puntuación es la **fracción de árboles que votan
  manzana** (`DTREES_PREDICT_SUM` suma las etiquetas 0/1 de los árboles). Con
  pocos árboles la puntuación toma pocos valores distintos (con 20, solo 21),
  lo que hace más tosca la calibración del umbral y las curvas ROC/PR; por
  eso el valor por defecto es 50.

Detalles de OpenCV que importan
-------------------------------
- `setCVFolds(0)`: por defecto OpenCV hace validación cruzada interna y poda
  los árboles, lo que es lento y innecesario en un bosque. Se desactiva.
- Las etiquetas se pasan como `int32`, así que OpenCV hace clasificación (no
  regresión).
- OpenCV usa su generador aleatorio global: se fija con `cv2.setRNGSeed` antes
  de entrenar para que los resultados se puedan repetir.

Hiperparámetros (ESQUEMA_PROYECTO.md, M7)
-----------------------------------------
`arboles`, `profundidad`, `min_muestras` (mínimo de muestras para dividir un
nodo), `variables_nodo` (0 = √nº de características) y `pixeles_por_clase`,
más los heredados (ventanas, `usar_textura`, umbral).

Importancia de las características
----------------------------------
Con `importancia` = True se calcula la importancia de cada variable (por
permutación sobre las muestras fuera de bolsa) y `importancia_variables()` la
devuelve con los nombres de `ExtractorCaracteristicas.nombres()`. Sirve para
la memoria: indica qué aporta cada característica (color, gris de manzana,
textura...). Hace el entrenamiento más lento, por eso está desactivada.
"""

from __future__ import annotations

import cv2
import numpy as np

from config import RANDOM_SEED
from src.modelos.por_pixel import PARAMS_COMUNES, RANGOS_COMUNES, ModeloPorPixel, combinar

TAMANO_BLOQUE = 50000        # píxeles que se puntúan a la vez


class RandomForest(ModeloPorPixel):
    nombre = "M7_random_forest"
    params_por_defecto = combinar(PARAMS_COMUNES, {
        "arboles": 50,
        "profundidad": 10,
        "min_muestras": 5,
        "variables_nodo": 3,        # ≈ √8 características; 0 = automático (√F)
        "importancia": False,
    })
    rangos = combinar(RANGOS_COMUNES, {
        "arboles": ("int", 20, 150, 10),
        "profundidad": ("int", 4, 20, 2),
        "min_muestras": ("int", 1, 31, 2),
        "variables_nodo": ("int", 1, 8, 1),
        "pixeles_por_clase": ("int", 100, 700, 100),
    })

    def __init__(self, params: dict | None = None, post_params: dict | None = None):
        super().__init__(params, post_params)
        self.bosque = None
        self.n_arboles = None

    def entrenar(self, x: np.ndarray, y: np.ndarray) -> None:
        x = np.ascontiguousarray(x, dtype=np.float32)
        n_caracteristicas = x.shape[1]
        variables = int(self.params["variables_nodo"])
        if variables > 0:
            variables = min(variables, n_caracteristicas)

        self.bosque = cv2.ml.RTrees_create()
        self.bosque.setMaxDepth(int(self.params["profundidad"]))
        self.bosque.setMinSampleCount(int(self.params["min_muestras"]))
        self.bosque.setActiveVarCount(variables)
        self.bosque.setCVFolds(0)                        # sin validación cruzada ni poda internas
        self.bosque.setUse1SERule(False)
        self.bosque.setTruncatePrunedTree(False)
        self.bosque.setCalculateVarImportance(bool(self.params["importancia"]))
        self.bosque.setTermCriteria((cv2.TERM_CRITERIA_MAX_ITER, int(self.params["arboles"]), 0))
        cv2.setRNGSeed(RANDOM_SEED)
        self.bosque.train(x, cv2.ml.ROW_SAMPLE, y.astype(np.int32))
        # Con el criterio de parada MAX_ITER, OpenCV construye exactamente `arboles` árboles
        self.n_arboles = int(self.params["arboles"])

    def probabilidad(self, x: np.ndarray) -> np.ndarray:
        if self.bosque is None:
            raise RuntimeError(f"{self.nombre}: llama a fit() antes de predecir.")
        resultado = np.empty(len(x), dtype=np.float32)
        for inicio in range(0, len(x), TAMANO_BLOQUE):
            bloque = np.ascontiguousarray(x[inicio:inicio + TAMANO_BLOQUE], dtype=np.float32)
            _, votos = self.bosque.predict(bloque, flags=cv2.ml.DTREES_PREDICT_SUM)
            resultado[inicio:inicio + len(bloque)] = votos.ravel() / self.n_arboles
        return np.clip(resultado, 0.0, 1.0)

    def importancia_variables(self) -> dict:
        """Importancia de cada característica (suma 1), de mayor a menor."""
        if self.bosque is None:
            raise RuntimeError(f"{self.nombre}: llama a fit() antes de pedir la importancia.")
        if not self.params["importancia"]:
            raise RuntimeError(f"{self.nombre}: crea el modelo con importancia=True.")
        valores = self.bosque.getVarImportance().ravel()
        nombres = self.extractor.nombres()
        orden = np.argsort(valores)[::-1]
        importancia = {}
        for posicion in orden:
            importancia[nombres[posicion]] = float(valores[posicion])
        return importancia
