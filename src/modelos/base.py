"""Interfaz común de los modelos (ESQUEMA_PROYECTO.md, §4).

Cada modelo recibe imágenes ya preprocesadas (`ImagenProcesada`, con las
representaciones `rgb`, `color` y `gris`) y devuelve:

- `score_map`: mapa uint8 0–255, mayor = más probable manzana. Es lo que usan
  las curvas ROC y PR (src/metricas/curvas.py trabaja con histogramas de 256
  niveles).
- `mascara_cruda`: decisión binaria del modelo, antes del postprocesado.
- `predict`: `mascara_cruda` + postprocesado morfológico y de componentes.

Los hiperparámetros se guardan en dos diccionarios: `params` (del modelo) y
`post` (del postprocesado). `espacio_busqueda(trial)` los propone para Optuna
(E3 y E4) y `con_params` crea un modelo nuevo con esos valores.
"""

from __future__ import annotations

from typing import Any, Sequence

import numpy as np

from src.preprocesado import postprocesado
from src.preprocesado.pipelines import ImagenProcesada, sugerir


class ModeloBase:
    nombre = "base"
    params_por_defecto: dict[str, Any] = {}
    rangos: dict[str, tuple] = {}

    def __init__(self, params: dict | None = None, post_params: dict | None = None):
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

    # --- hiperparámetros -------------------------------------------------------
    @classmethod
    def espacio_busqueda(cls, trial: Any) -> tuple[dict, dict]:
        params = {}
        for clave, rango in cls.rangos.items():
            params[clave] = sugerir(trial, "modelo_" + clave, rango)
        post_params = {}
        for clave, rango in postprocesado.RANGOS.items():
            post_params[clave] = sugerir(trial, "post_" + clave, rango)
        return params, post_params

    def con_params(self, params: dict, post_params: dict | None = None) -> "ModeloBase":
        nuevos_params = dict(self.params)
        nuevos_params.update(params)
        nuevo_post = dict(self.post)
        if post_params is not None:
            nuevo_post.update(post_params)
        return type(self)(nuevos_params, nuevo_post)

    # --- entrenamiento e inferencia -------------------------------------------
    def fit(self, imagenes: Sequence[ImagenProcesada], mascaras: Sequence[np.ndarray]) -> "ModeloBase":
        """Por defecto no aprende nada (modelos no supervisados)."""
        return self

    def score_map(self, imagen: ImagenProcesada) -> np.ndarray:
        """Mapa uint8 H×W: mayor = más manzana."""
        raise NotImplementedError

    def mascara_cruda(self, imagen: ImagenProcesada) -> np.ndarray:
        """Máscara booleana H×W antes del postprocesado."""
        raise NotImplementedError

    def predict(self, imagen: ImagenProcesada) -> np.ndarray:
        return postprocesado.postprocesar(self.mascara_cruda(imagen), **self.post)

    def __repr__(self) -> str:
        return f"{type(self).__name__}(params={self.params}, post={self.post})"
