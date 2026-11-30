"""Configuraciones de preprocesado P0…P6 (ESQUEMA_PROYECTO.md, §3.4).

Una configuración es una cadena de pasos `imagen RGB → imagen RGB` (filtros y
contraste) seguida de dos representaciones finales que consumen los modelos:

- `color`: la imagen en el espacio de color de la configuración (RGB en P0–P4,
  Lab en P5–P6), para los modelos que trabajan con vectores de color.
- `gris`: un único canal uint8 para los modelos de un canal (umbralización).
  En P0–P4 es el gris estándar; en P5 el "gris de manzana" fijo
  (Cr + 255 − Cb)/2 y en P6 la retroproyección del histograma Cr–Cb
  aprendida en train (EDA, sección 6).

Los parámetros de cada paso se nombran `paso__parametro` (p. ej.
`bilateral__d`). En E2 se usan los valores por defecto; en E4 Optuna propone
otros con `espacio_busqueda(trial)` y se aplican con `con_params(...)`.
"""

from __future__ import annotations

import copy
from dataclasses import dataclass, field
from typing import Any, Callable, Sequence

import cv2
import numpy as np

from src.preprocesado.color import HistogramBackprojection, gray_cr_minus_cb, gray_standard
from src.preprocesado.contraste import clahe, correccion_gamma
from src.preprocesado.filtros import (
    filtro_bilateral,
    filtro_gaussiano,
    filtro_kalman,
    filtro_media,
    filtro_mediana,
)

# Rangos de búsqueda para Optuna (E4). Las ventanas están en píxeles a la escala
# de trabajo (config.IMAGE_SCALE = 0,5), donde una manzana tiene r ≈ 6 px: por
# eso no se pasa de 7–9 px, o el filtro mezclaría la manzana con las hojas.
# Formato: ("int", min, max, paso) | ("float", min, max, log) | ("cat", opciones)
RANGOS: dict[Callable, dict[str, tuple]] = {
    filtro_media: {"k": ("int", 3, 7, 2)},
    filtro_gaussiano: {"k": ("int", 3, 9, 2), "sigma": ("float", 0.3, 3.0, False)},
    filtro_mediana: {"k": ("int", 3, 7, 2)},
    filtro_bilateral: {
        "d": ("int", 3, 9, 2),
        "sigma_color": ("float", 10.0, 100.0, False),
        "sigma_espacio": ("float", 1.0, 10.0, False),
    },
    filtro_kalman: {"q": ("float", 1.0, 200.0, True), "r": ("float", 10.0, 1000.0, True)},
    clahe: {"limite": ("float", 1.0, 4.0, False), "rejilla": ("int", 4, 16, 4)},
    correccion_gamma: {"gamma": ("float", 0.4, 1.5, False)},
}
RANGOS_RETROPROYECCION = {"bins": ("int", 16, 64, 8)}

_CONVERSIONES = {
    "RGB": None,
    "Lab": cv2.COLOR_RGB2LAB,
    "HSV": cv2.COLOR_RGB2HSV,
    "YCrCb": cv2.COLOR_RGB2YCrCb,
}


def sugerir(trial: Any, nombre: str, rango: tuple) -> Any:
    tipo = rango[0]
    if tipo == "int":
        return trial.suggest_int(nombre, rango[1], rango[2], step=rango[3])
    if tipo == "float":
        return trial.suggest_float(nombre, rango[1], rango[2], log=rango[3])
    if tipo == "cat":
        return trial.suggest_categorical(nombre, list(rango[1]))
    raise ValueError(f"Tipo de rango desconocido: {tipo}")


@dataclass
class Paso:
    nombre: str
    funcion: Callable[..., np.ndarray]
    params: dict[str, Any] = field(default_factory=dict)

    def __call__(self, imagen: np.ndarray) -> np.ndarray:
        return self.funcion(imagen, **self.params)


@dataclass
class ImagenProcesada:
    rgb: np.ndarray      # uint8 H×W×3, tras filtros y contraste
    color: np.ndarray    # uint8 H×W×3 en el espacio de color de la configuración
    gris: np.ndarray     # uint8 H×W, mayor = más manzana (salvo el gris estándar)


@dataclass
class Pipeline:
    id: str
    descripcion: str
    pasos: list[Paso] = field(default_factory=list)
    espacio_color: str = "RGB"
    gris: str = "estandar"  # "estandar" | "manzana" | "retroproyeccion"
    retro_params: dict[str, Any] = field(
        default_factory=lambda: {"color_space": "YCrCb", "channels": (1, 2), "bins": 32}
    )
    _retro: HistogramBackprojection | None = field(default=None, repr=False)

    # --- parámetros -----------------------------------------------------------
    def params(self) -> dict[str, Any]:
        valores = {f"{p.nombre}__{k}": v for p in self.pasos for k, v in p.params.items()}
        if self.gris == "retroproyeccion":
            valores["retro__bins"] = self.retro_params["bins"]
        return valores

    def con_params(self, valores: dict[str, Any]) -> "Pipeline":
        """Copia de la configuración con algunos parámetros cambiados."""
        nueva = copy.deepcopy(self)
        nueva._retro = None
        pasos = {p.nombre: p for p in nueva.pasos}
        for clave, valor in valores.items():
            nombre, _, parametro = clave.partition("__")
            if nombre == "retro" and nueva.gris == "retroproyeccion":
                nueva.retro_params[parametro] = valor
            elif nombre in pasos and parametro in pasos[nombre].params:
                pasos[nombre].params[parametro] = valor
            else:
                raise KeyError(f"Parámetro desconocido en {self.id}: {clave}")
        return nueva

    def espacio_busqueda(self, trial: Any, prefijo: str = "pre") -> dict[str, Any]:
        """Propone valores para todos los parámetros con rango definido (E4)."""
        valores: dict[str, Any] = {}
        for paso in self.pasos:
            for parametro, rango in RANGOS.get(paso.funcion, {}).items():
                clave = f"{paso.nombre}__{parametro}"
                valores[clave] = sugerir(trial, f"{prefijo}_{clave}", rango)
        if self.gris == "retroproyeccion":
            for parametro, rango in RANGOS_RETROPROYECCION.items():
                clave = f"retro__{parametro}"
                valores[clave] = sugerir(trial, f"{prefijo}_{clave}", rango)
        return valores

    # --- aplicación -----------------------------------------------------------
    def filtrar(self, imagen_rgb: np.ndarray) -> np.ndarray:
        for paso in self.pasos:
            imagen_rgb = paso(imagen_rgb)
        return imagen_rgb

    @property
    def necesita_fit(self) -> bool:
        return self.gris == "retroproyeccion"

    def fit(self, imagenes_rgb: Sequence[np.ndarray], mascaras: Sequence[np.ndarray]) -> "Pipeline":
        """Aprende la retroproyección (P6) sobre las imágenes de train ya filtradas."""
        if self.necesita_fit:
            self._retro = HistogramBackprojection(**self.retro_params).fit(
                [self.filtrar(img) for img in imagenes_rgb], mascaras
            )
        return self

    def aplicar(self, imagen_rgb: np.ndarray) -> ImagenProcesada:
        rgb = self.filtrar(imagen_rgb)
        conversion = _CONVERSIONES[self.espacio_color]
        color = rgb if conversion is None else cv2.cvtColor(rgb, conversion)
        if self.gris == "estandar":
            gris = gray_standard(rgb)
        elif self.gris == "manzana":
            gris = gray_cr_minus_cb(rgb)
        elif self.gris == "retroproyeccion":
            if self._retro is None:
                raise RuntimeError(f"{self.id}: llama a fit() antes de aplicar().")
            gris = self._retro.transform(rgb)
        else:
            raise ValueError(f"Tipo de gris desconocido: {self.gris}")
        return ImagenProcesada(rgb=rgb, color=color, gris=gris)


def _bilateral_clahe() -> list[Paso]:
    return [
        Paso("bilateral", filtro_bilateral, {"d": 7, "sigma_color": 40.0, "sigma_espacio": 5.0}),
        Paso("clahe", clahe, {"limite": 2.0, "rejilla": 8}),
    ]


def configuraciones() -> dict[str, Pipeline]:
    """Las configuraciones de la ablación (§6.1), con parámetros por defecto."""
    return {
        "P0": Pipeline("P0", "Sin preprocesado (RGB crudo / gris estándar)"),
        "P1": Pipeline("P1", "Gaussiano", [Paso("gaussiano", filtro_gaussiano, {"k": 5, "sigma": 1.0})]),
        "P2": Pipeline("P2", "Mediana", [Paso("mediana", filtro_mediana, {"k": 5})]),
        "P3": Pipeline("P3", "Bilateral", [
            Paso("bilateral", filtro_bilateral, {"d": 7, "sigma_color": 40.0, "sigma_espacio": 5.0})
        ]),
        "PK": Pipeline("PK", "Kalman por filas y columnas", [
            Paso("kalman", filtro_kalman, {"q": 20.0, "r": 100.0})
        ]),
        "P4": Pipeline("P4", "Bilateral + CLAHE(L*)", _bilateral_clahe()),
        "P5": Pipeline(
            "P5", "Bilateral + CLAHE + Lab + gris de manzana (Cr + 255 − Cb)/2",
            _bilateral_clahe(), espacio_color="Lab", gris="manzana",
        ),
        "P6": Pipeline(
            "P6", "Bilateral + CLAHE + Lab + retroproyección Cr–Cb",
            _bilateral_clahe(), espacio_color="Lab", gris="retroproyeccion",
        ),
    }


# Filtros sueltos para el experimento de robustez al ruido (§3.1).
FILTROS_ROBUSTEZ: dict[str, list[Paso]] = {
    "ninguno": [],
    "media": [Paso("media", filtro_media, {"k": 3})],
    "gaussiano": [Paso("gaussiano", filtro_gaussiano, {"k": 5, "sigma": 1.0})],
    "mediana": [Paso("mediana", filtro_mediana, {"k": 3})],
    "bilateral": [Paso("bilateral", filtro_bilateral, {"d": 7, "sigma_color": 40.0, "sigma_espacio": 5.0})],
    "kalman": [Paso("kalman", filtro_kalman, {"q": 20.0, "r": 100.0})],
}

