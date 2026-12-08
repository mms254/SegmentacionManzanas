"""M7: Random Forest por píxel, con 'cv2.ml.RTrees'.

El muestreo, las características y la calibración del umbral los hace
'ModeloPorPixel' (src/modelos/por_pixel.py). La puntuación es la fracción de
árboles que votan manzana ('DTREES_PREDICT_SUM'). Con pocos árboles toma pocos
valores distintos (con 20, solo 21) y la calibración del umbral queda tosca,
por eso por defecto hay 50.

Detalles de OpenCV:
- 'setCVFolds(0)' desactiva la validación cruzada interna y la poda de cada
  árbol, que son lentas e innecesarias en un bosque.
- Las etiquetas se pasan como int32 para que haga clasificación y no regresión.
- La semilla se fija con 'cv2.setRNGSeed' antes de entrenar, porque OpenCV usa
  su generador aleatorio global.

Con 'importancia' = True se calcula la importancia de cada característica por
permutación y 'importancia_variables()' la devuelve con sus nombres. Hace el
entrenamiento más lento, por eso está desactivada.
"""

import cv2
import numpy as np

from config import RANDOM_SEED
from src.modelos.por_pixel import PARAMS_COMUNES, RANGOS_COMUNES, ModeloPorPixel

TAMANO_BLOQUE = 50000        # píxeles que se puntúan a la vez


PARAMS = dict(PARAMS_COMUNES)
PARAMS.update({
    "arboles": 50,
    "profundidad": 10,
    "min_muestras": 5,
    "variables_nodo": 3,        # ≈ √8 características; 0 = automático (√F)
    "importancia": False,
})
RANGOS = dict(RANGOS_COMUNES)
RANGOS.update({
    "arboles": ("int", 20, 150, 10),
    "profundidad": ("int", 4, 20, 2),
    "min_muestras": ("int", 1, 31, 2),
    "variables_nodo": ("int", 1, 8, 1),
    "pixeles_por_clase": ("int", 100, 700, 100),
})


class RandomForest(ModeloPorPixel):
    nombre = "M7_random_forest"
    params_por_defecto = PARAMS
    rangos = RANGOS

    def __init__(self, params=None, post_params=None):
        super().__init__(params, post_params)
        self.bosque = None
        self.n_arboles = None

    def entrenar(self, x, y):
        """Construye el bosque con 'cv2.ml.RTrees', sin validación cruzada ni poda internas."""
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
        # Con el criterio de parada MAX_ITER, OpenCV construye exactamente 'arboles' árboles
        self.n_arboles = int(self.params["arboles"])

    def probabilidad(self, x):
        """Fracción de árboles que votan manzana, por bloques."""
        if self.bosque is None:
            raise RuntimeError(f"{self.nombre}: llama a fit() antes de predecir.")
        resultado = np.empty(len(x), dtype=np.float32)
        for inicio in range(0, len(x), TAMANO_BLOQUE):
            bloque = np.ascontiguousarray(x[inicio:inicio + TAMANO_BLOQUE], dtype=np.float32)
            _, votos = self.bosque.predict(bloque, flags=cv2.ml.DTREES_PREDICT_SUM)
            resultado[inicio:inicio + len(bloque)] = votos.ravel() / self.n_arboles
        return np.clip(resultado, 0.0, 1.0)

    def importancia_variables(self):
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
