"""Interfaz común de los modelos (ESQUEMA_PROYECTO.md, §4).

Cada modelo recibe imágenes ya preprocesadas (`ImagenProcesada`, con las
representaciones `rgb`, `color` y `gris`) y devuelve:

- `score_map`: mapa uint8 0–255, mayor = más probable manzana. Es lo que usan
  las curvas ROC y PR (src/metricas/curvas.py trabaja con histogramas de 256
  niveles).
- `mascara_cruda`: decisión binaria del modelo, antes del postprocesado.
- `predict`: `mascara_cruda` + postprocesado morfológico y de componentes.

Los hiperparámetros se guardan en dos diccionarios: `params` (del modelo) y
`post` (del postprocesado). `espacio_busqueda(trial)` devuelve ambos para
Optuna (E3 y E4) y `con_params` crea un modelo nuevo con esos valores.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any, Sequence

import numpy as np

from src.preprocesado import postprocesado as post
from src.preprocesado.pipelines import ImagenProcesada, sugerir


class ModeloBase(ABC):
    nombre: str = "base"
    params_por_defecto: dict[str, Any] = {}
    rangos: dict[str, tuple] = {}

    def __init__(self, params: dict[str, Any] | None = None, post_params: dict[str, Any] | None = None):
        desconocidos = set(params or {}) - set(self.params_por_defecto)
        if desconocidos:
            raise KeyError(f"{self.nombre}: parámetros desconocidos {sorted(desconocidos)}")
        self.params: dict[str, Any] = {**self.params_por_defecto, **(params or {})}
        self.post: dict[str, Any] = {**post.PARAMS_POR_DEFECTO, **(post_params or {})}

    # --- hiperparámetros -------------------------------------------------------
    @classmethod
    def espacio_busqueda(cls, trial: Any) -> tuple[dict[str, Any], dict[str, Any]]:
        params = {k: sugerir(trial, f"modelo_{k}", r) for k, r in cls.rangos.items()}
        post_params = {k: sugerir(trial, f"post_{k}", r) for k, r in post.RANGOS.items()}
        return params, post_params

    def con_params(self, params: dict[str, Any], post_params: dict[str, Any] | None = None) -> "ModeloBase":
        return type(self)({**self.params, **params}, {**self.post, **(post_params or {})})

    # --- entrenamiento e inferencia -------------------------------------------
    def fit(self, imagenes: Sequence[ImagenProcesada], mascaras: Sequence[np.ndarray]) -> "ModeloBase":
        """Por defecto no aprende nada (modelos no supervisados)."""
        return self

    @abstractmethod
    def score_map(self, imagen: ImagenProcesada) -> np.ndarray:
        """Mapa uint8 H×W: mayor = más manzana."""

    @abstractmethod
    def mascara_cruda(self, imagen: ImagenProcesada) -> np.ndarray:
        """Máscara booleana H×W antes del postprocesado."""

    def predict(self, imagen: ImagenProcesada) -> np.ndarray:
        return post.postprocesar(self.mascara_cruda(imagen), **self.post)

    def __repr__(self) -> str:
        return f"{type(self).__name__}(params={self.params}, post={self.post})"
