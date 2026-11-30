"""Utilidades compartidas por los scripts de experimentos."""

from __future__ import annotations

import sys
from pathlib import Path

RAIZ = Path(__file__).resolve().parents[1]
if str(RAIZ) not in sys.path:
    sys.path.insert(0, str(RAIZ))

import numpy as np  # noqa: E402

from config import FIGURAS_DIR, IMAGE_SCALE, TABLAS_DIR  # noqa: E402
from src.datos.loader import load_dataset, stratified_split  # noqa: E402
from src.evaluacion import Muestra, reducir  # noqa: E402


def cargar_splits(escala: float = IMAGE_SCALE) -> dict[str, list[Muestra]]:
    """Carga el dataset y devuelve train/validation/test ya reducidos."""
    samples = load_dataset()
    split = stratified_split(samples)
    return {
        "train": reducir(samples, split.train, escala),
        "validation": reducir(samples, split.validation, escala),
        "test": reducir(samples, split.test, escala),
    }


def superposicion(imagen: np.ndarray, verdad: np.ndarray, prediccion: np.ndarray) -> np.ndarray:
    """Imagen atenuada con TP en verde, FP en rojo y FN en azul."""
    salida = (imagen.astype(np.float32) * 0.45).astype(np.uint8)
    salida[verdad & prediccion] = (0, 220, 0)
    salida[~verdad & prediccion] = (230, 0, 0)
    salida[verdad & ~prediccion] = (40, 120, 255)
    return salida


__all__ = ["RAIZ", "TABLAS_DIR", "FIGURAS_DIR", "cargar_splits", "superposicion"]
