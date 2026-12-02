"""Interfaz común de los modelos.

Cada modelo recibe imágenes ya preprocesadas (`ImagenProcesada`, con `rgb`,
`color` y `gris`) e implementa:

- `fit(imagenes, mascaras)`: lo que aprenda con las imágenes de train (por
  defecto, nada).
- `score_map(imagen)`: mapa uint8 0–255, mayor = más probable manzana. Es lo
  que usan las curvas ROC y PR.
- `mascara_cruda(mapa)`: decisión binaria a partir de ese mapa, antes del
  postprocesado.

`predecir(imagen)` junta los dos pasos y aplica el postprocesado; devuelve la
máscara final y el mapa, para no calcular el mapa dos veces.

Los hiperparámetros se guardan en dos diccionarios: `params` (del modelo) y
`post` (del postprocesado). `espacio_busqueda(trial)` los propone para Optuna
(E3 y E4).
"""

from src.preprocesado import postprocesado
from src.preprocesado.pipelines import sugerir


class ModeloBase:
    nombre = "base"
    params_por_defecto = {}
    rangos = {}
    # Parámetros del primer intento de Optuna. Si es None, se usan los de
    # params_por_defecto que tienen rango: la búsqueda arranca de una configuración conocida.
    params_iniciales_optuna = None

    def __init__(self, params=None, post_params=None):
        self.params = dict(self.params_por_defecto)
        if params is not None:
            for clave, valor in params.items():
                if clave not in self.params_por_defecto:
                    raise KeyError(f"{self.nombre}: parámetro desconocido {clave}")
                self.params[clave] = valor
        self.post = dict(postprocesado.PARAMS_POR_DEFECTO)
        if post_params is not None:
            for clave, valor in post_params.items():
                self.post[clave] = valor

    # --- hiperparámetros para Optuna -----------------------------------------------
    @classmethod
    def espacio_busqueda(cls, trial):
        """Propone un valor para cada parámetro con rango (prefijo "modelo_") y del postprocesado ("post_")."""
        params = {}
        for clave, rango in cls.rangos.items():
            params[clave] = sugerir(trial, "modelo_" + clave, rango)
        post_params = {}
        for clave, rango in postprocesado.RANGOS.items():
            post_params[clave] = sugerir(trial, "post_" + clave, rango)
        return params, post_params

    @classmethod
    def intento_inicial(cls):
        """Primer intento de Optuna, con los mismos nombres que usa `espacio_busqueda`."""
        iniciales = cls.params_iniciales_optuna
        if iniciales is None:
            iniciales = {}
            for clave in cls.rangos:
                iniciales[clave] = cls.params_por_defecto[clave]
        intento = {}
        for clave, valor in iniciales.items():
            intento["modelo_" + clave] = valor
        for clave, valor in postprocesado.PARAMS_POR_DEFECTO.items():
            intento["post_" + clave] = valor
        return intento

    # --- entrenamiento y predicción ------------------------------------------------
    def fit(self, imagenes, mascaras):
        """Por defecto no aprende nada."""
        return self

    def score_map(self, imagen):
        raise NotImplementedError

    def mascara_cruda(self, mapa):
        raise NotImplementedError

    def predecir(self, imagen):
        """Máscara postprocesada y mapa de puntuación de una imagen."""
        mapa = self.score_map(imagen)
        mascara = postprocesado.postprocesar(self.mascara_cruda(mapa), **self.post)
        return mascara, mapa

    def __repr__(self):
        return f"{type(self).__name__}(params={self.params}, post={self.post})"
