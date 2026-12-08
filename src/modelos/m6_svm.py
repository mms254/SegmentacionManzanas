"""M6: máquina de vectores soporte (SVM) por píxel, con 'cv2.ml.SVM'.

El muestreo, las características y la calibración del umbral los hace
'ModeloPorPixel' (src/modelos/por_pixel.py). Se usa 'C_SVC' con núcleo RBF o
lineal (con el lineal no se propone 'gamma'), y la distancia con signo al
hiperplano ('RAW_OUTPUT') se pasa por una sigmoide para dejarla entre 0 y 1.
Como la sigmoide es monótona, no cambia las curvas ROC y PR. No hacen falta
pesos de clase, porque el muestreo ya está balanceado.

OpenCV da la salida cruda positiva para la clase con la etiqueta menor (el
fondo), al revés de lo que se esperaría. Para no depender de eso, tras entrenar
se comprueba con las muestras de entrenamiento qué signo corresponde a manzana
y se guarda en 'self.signo'.

El entrenamiento crece más que linealmente con el nº de muestras, así que por
defecto se usan 100 píxeles por clase y por imagen (≈ 16 000 muestras con 80
imágenes) y 'paso_prediccion' = 3.
"""

import cv2
import numpy as np

from src.modelos.por_pixel import PARAMS_COMUNES, RANGOS_COMUNES, ModeloPorPixel
from src.preprocesado import postprocesado
from src.preprocesado.pipelines import sugerir

NUCLEOS = ("rbf", "lineal")
TAMANO_BLOQUE = 20000        # píxeles que se puntúan a la vez
MUESTRA_SIGNO = 4000         # muestras de entrenamiento para comprobar el signo


PARAMS = dict(PARAMS_COMUNES)
PARAMS.update({
    "nucleo": "rbf",
    "C": 1.0,
    "gamma": 0.1,
    "pixeles_por_clase": 100,
    "paso_prediccion": 3,
})
RANGOS = dict(RANGOS_COMUNES)
RANGOS.update({
    "nucleo": ("cat", NUCLEOS),
    "C": ("float", 0.1, 100.0, True),
    "gamma": ("float", 0.01, 1.0, True),
})


class SVM(ModeloPorPixel):
    nombre = "M6_svm"
    params_por_defecto = PARAMS
    rangos = RANGOS

    def __init__(self, params=None, post_params=None):
        super().__init__(params, post_params)
        self.svm = None
        self.signo = 1.0

    @classmethod
    def espacio_busqueda(cls, trial):
        """Búsqueda condicional: con el núcleo lineal no se propone 'gamma'."""
        params = {}
        for clave, rango in cls.rangos.items():
            if clave == "gamma" and params["nucleo"] == "lineal":
                continue
            params[clave] = sugerir(trial, "modelo_" + clave, rango)
        post_params = {}
        for clave, rango in postprocesado.RANGOS.items():
            post_params[clave] = sugerir(trial, "post_" + clave, rango)
        return params, post_params

    def entrenar(self, x, y):
        """Entrena la SVM y averigua qué signo de su salida corresponde a manzana."""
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

        # Signo de la salida cruda: positivo debe significar "manzana"
        indices = np.linspace(0, len(x) - 1, min(MUESTRA_SIGNO, len(x))).astype(int)
        _, crudo = self.svm.predict(x[indices], flags=cv2.ml.STAT_MODEL_RAW_OUTPUT)
        crudo = crudo.ravel()
        etiquetas = y[indices]
        if crudo[etiquetas == 1].mean() >= crudo[etiquetas == 0].mean():
            self.signo = 1.0
        else:
            self.signo = -1.0

    def distancia(self, x):
        """Distancia con signo al hiperplano (positiva = manzana)."""
        resultado = np.empty(len(x), dtype=np.float32)
        for inicio in range(0, len(x), TAMANO_BLOQUE):
            bloque = np.ascontiguousarray(x[inicio:inicio + TAMANO_BLOQUE], dtype=np.float32)
            _, crudo = self.svm.predict(bloque, flags=cv2.ml.STAT_MODEL_RAW_OUTPUT)
            resultado[inicio:inicio + len(bloque)] = self.signo * crudo.ravel()
        return resultado

    def probabilidad(self, x):
        """Sigmoide de la distancia al hiperplano: 0,5 en la frontera."""
        if self.svm is None:
            raise RuntimeError(f"{self.nombre}: llama a fit() antes de predecir.")
        distancia = np.clip(self.distancia(x), -30.0, 30.0)
        return (1.0 / (1.0 + np.exp(-distancia))).astype(np.float32)
