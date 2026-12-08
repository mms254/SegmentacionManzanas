"""M3: mezcla de gaussianas (GMM) por píxel, con 'cv2.ml.EM'.

El muestreo, las características y la calibración del umbral los hace
'ModeloPorPixel' (src/modelos/por_pixel.py). Aquí se ajusta una mezcla con los
píxeles de manzana y otra con los de fondo, que necesita más componentes porque
junta hojas al sol y en sombra, cielo, tronco y hierba. La puntuación es
P(manzana | x) con priors iguales, porque el muestreo ya está balanceado, y el
desequilibrio real lo corrige la calibración del umbral.

La log-verosimilitud se calcula con NumPy a partir de los parámetros de EM
('getMeans', 'getCovs', 'getWeights'), porque 'predict2' solo acepta una muestra
por llamada. Coincide con 'predict2' con covarianza diagonal y completa. Con
covarianza esférica OpenCV usa log σ² en lugar de d x log σ² en el determinante,
y aquí se usa la fórmula correcta.
"""

import cv2
import numpy as np

from config import RANDOM_SEED
from src.modelos.por_pixel import PARAMS_COMUNES, RANGOS_COMUNES, ModeloPorPixel

TIPOS_COVARIANZA = {
    "esferica": cv2.ml.EM_COV_MAT_SPHERICAL,
    "diagonal": cv2.ml.EM_COV_MAT_DIAGONAL,
    "completa": cv2.ml.EM_COV_MAT_GENERIC,
}
TAMANO_BLOQUE = 50000        # píxeles que se puntúan a la vez
LIMITE_DIFERENCIA = 50.0     # evita desbordar exp() con diferencias de log-verosimilitud enormes
# Se suma a la diagonal de cada covarianza para poder invertirla. Hace falta con
# covarianza completa y el gris estándar sin textura: el gris es casi una
# combinación lineal de R, G y B y la matriz sale singular. Las características
# están estandarizadas (varianza ≈ 1), así que no cambia el resto de casos.
REGULARIZACION = 1e-6

PARAMS = dict(PARAMS_COMUNES)
PARAMS.update({
    "componentes_manzana": 3,
    "componentes_fondo": 6,
    "covarianza": "diagonal",
    "iteraciones": 100,
    "paso_prediccion": 2,
})
RANGOS = dict(RANGOS_COMUNES)
RANGOS.update({
    "componentes_manzana": ("int", 1, 8, 1),
    "componentes_fondo": ("int", 2, 12, 1),
    "covarianza": ("cat", ("esferica", "diagonal", "completa")),
    "pixeles_por_clase": ("int", 100, 700, 100),
})


def entrenar_mezcla(x, componentes, covarianza, iteraciones):
    """Ajusta una mezcla de gaussianas con EM y la devuelve (cv2.ml.EM)."""
    mezcla = cv2.ml.EM_create()
    mezcla.setClustersNumber(int(componentes))
    mezcla.setCovarianceMatrixType(TIPOS_COVARIANZA[covarianza])
    mezcla.setTermCriteria((cv2.TERM_CRITERIA_COUNT + cv2.TERM_CRITERIA_EPS, int(iteraciones), 1e-4))
    cv2.setRNGSeed(RANDOM_SEED)       # la inicialización de EM (k-means) es aleatoria
    mezcla.trainEM(np.ascontiguousarray(x, dtype=np.float64))
    return mezcla


class ParametrosMezcla:
    """Medias, inversas de las covarianzas y constantes de cada componente.

    Se calculan una sola vez tras entrenar para no invertir las matrices en
    cada imagen.
    """

    def __init__(self, mezcla):
        self.medias = np.asarray(mezcla.getMeans(), dtype=np.float64)
        pesos = np.asarray(mezcla.getWeights(), dtype=np.float64).ravel()
        covarianzas = mezcla.getCovs()
        dimension = self.medias.shape[1]
        self.inversas = []
        self.constantes = []
        for k in range(len(pesos)):
            covarianza = np.asarray(covarianzas[k], dtype=np.float64) + REGULARIZACION * np.eye(dimension)
            _, log_determinante = np.linalg.slogdet(covarianza)
            self.inversas.append(np.linalg.inv(covarianza))
            # log π_k − ½ (d·log 2π + log |Σ_k|)
            constante = np.log(max(pesos[k], 1e-300)) - 0.5 * (dimension * np.log(2.0 * np.pi) + log_determinante)
            self.constantes.append(constante)

    def log_verosimilitud(self, x):
        """log p(x) de cada fila de x, con log-sum-exp para que sea estable."""
        x = np.asarray(x, dtype=np.float64)
        n_componentes = len(self.constantes)
        por_componente = np.empty((len(x), n_componentes), dtype=np.float64)
        for k in range(n_componentes):
            diferencia = x - self.medias[k]
            mahalanobis = np.sum((diferencia @ self.inversas[k]) * diferencia, axis=1)
            por_componente[:, k] = self.constantes[k] - 0.5 * mahalanobis
        maximo = por_componente.max(axis=1)
        return maximo + np.log(np.sum(np.exp(por_componente - maximo[:, None]), axis=1))


class GMM(ModeloPorPixel):
    nombre = "M3_gmm"
    params_por_defecto = PARAMS
    rangos = RANGOS

    def __init__(self, params=None, post_params=None):
        super().__init__(params, post_params)
        self.mezcla_manzana = None
        self.mezcla_fondo = None
        self.parametros_manzana = None
        self.parametros_fondo = None

    def entrenar(self, x, y):
        """Ajusta una mezcla para los píxeles de manzana y otra para los de fondo."""
        covarianza = self.params["covarianza"]
        iteraciones = int(self.params["iteraciones"])
        x_manzana = x[y == 1]
        x_fondo = x[y == 0]
        # No puede haber más componentes que muestras
        componentes_manzana = min(int(self.params["componentes_manzana"]), len(x_manzana))
        componentes_fondo = min(int(self.params["componentes_fondo"]), len(x_fondo))
        self.mezcla_manzana = entrenar_mezcla(x_manzana, componentes_manzana, covarianza, iteraciones)
        self.mezcla_fondo = entrenar_mezcla(x_fondo, componentes_fondo, covarianza, iteraciones)
        self.parametros_manzana = ParametrosMezcla(self.mezcla_manzana)
        self.parametros_fondo = ParametrosMezcla(self.mezcla_fondo)

    def probabilidad(self, x):
        """P(manzana | x) con la razón de verosimilitudes de las dos mezclas, por bloques para no gastar memoria."""
        if self.parametros_manzana is None:
            raise RuntimeError(f"{self.nombre}: llama a fit() antes de predecir.")
        resultado = np.empty(len(x), dtype=np.float32)
        for inicio in range(0, len(x), TAMANO_BLOQUE):
            bloque = x[inicio:inicio + TAMANO_BLOQUE]
            log_manzana = self.parametros_manzana.log_verosimilitud(bloque)
            log_fondo = self.parametros_fondo.log_verosimilitud(bloque)
            diferencia = np.clip(log_fondo - log_manzana, -LIMITE_DIFERENCIA, LIMITE_DIFERENCIA)
            resultado[inicio:inicio + len(bloque)] = 1.0 / (1.0 + np.exp(diferencia))
        return resultado
