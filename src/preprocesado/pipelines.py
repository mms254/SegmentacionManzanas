"""Configuraciones de preprocesado P0…P6 (ESQUEMA_PROYECTO.md, §3.4).

Una configuración es una cadena de pasos `imagen RGB → imagen RGB` (filtros y
contraste) seguida de dos representaciones que consumen los modelos:

- `color`: la imagen en el espacio de color de la configuración (RGB en P0–P4,
  Lab en P5–P6), para los modelos que trabajan con vectores de color.
- `gris`: un único canal uint8 para los modelos de un canal (umbralización).
  En P0–P4 es el gris estándar; en P5 el "gris de manzana" (Cr + 255 − Cb)/2
  y en P6 la retroproyección del histograma Cr–Cb aprendida en train
  (EDA, sección 6). El tipo "ponderado", peso·Cr + (1 − peso)·(255 − Cb),
  generaliza el gris de manzana (peso = 0,5) para que Optuna ajuste el peso.

Los parámetros de cada paso se nombran `paso__parametro` (p. ej.
`bilateral__d`). En E2 se usan los valores por defecto; en E4 Optuna propone
otros con `espacio_busqueda(trial)` y se aplican con `con_params(...)`.
"""

from __future__ import annotations

import copy
from dataclasses import dataclass
from typing import Any, Callable, Sequence

import cv2
import numpy as np

from src.preprocesado.color import HistogramBackprojection, gray_cr_minus_cb, gray_standard
from src.preprocesado.contraste import clahe
from src.preprocesado.filtros import filtro_bilateral, filtro_gaussiano, filtro_media, filtro_mediana

# Rangos de búsqueda para Optuna (E4), por nombre de paso. Las ventanas están en
# píxeles a la escala de trabajo (0,5), donde una manzana tiene r ≈ 6 px: por eso
# no se pasa de 7–9 px, o el filtro mezclaría la manzana con las hojas.
# Formato: ("int", mínimo, máximo, paso) | ("float", mínimo, máximo, logarítmico) | ("cat", opciones)
RANGOS = {
    "media": {"k": ("int", 3, 7, 2)},
    "gaussiano": {"k": ("int", 3, 9, 2), "sigma": ("float", 0.3, 3.0, False)},
    "mediana": {"k": ("int", 3, 7, 2)},
    "bilateral": {
        "d": ("int", 3, 9, 2),
        "sigma_color": ("float", 10.0, 100.0, False),
        "sigma_espacio": ("float", 1.0, 10.0, False),
    },
    "clahe": {"limite": ("float", 1.0, 4.0, False), "rejilla": ("int", 4, 16, 4)},
    "gamma": {"gamma": ("float", 0.4, 1.5, False)},
}
RANGOS_RETROPROYECCION = {"bins": ("int", 16, 64, 8)}
RANGOS_PONDERADO = {"peso_cr": ("float", 0.0, 1.0, False)}

CONVERSIONES = {
    "RGB": None,
    "Lab": cv2.COLOR_RGB2LAB,
    "HSV": cv2.COLOR_RGB2HSV,
    "YCrCb": cv2.COLOR_RGB2YCrCb,
}


def sugerir(trial: Any, nombre: str, rango: tuple) -> Any:
    """Pide a Optuna un valor dentro de `rango`."""
    tipo = rango[0]
    if tipo == "int":
        return trial.suggest_int(nombre, rango[1], rango[2], step=rango[3])
    if tipo == "float":
        return trial.suggest_float(nombre, rango[1], rango[2], log=rango[3])
    if tipo == "cat":
        return trial.suggest_categorical(nombre, list(rango[1]))
    raise ValueError(f"Tipo de rango desconocido: {tipo}")


class Paso:
    """Un paso de la cadena: una función y sus parámetros."""

    def __init__(self, nombre: str, funcion: Callable[..., np.ndarray], params: dict | None = None):
        self.nombre = nombre
        self.funcion = funcion
        if params is None:
            params = {}
        self.params = params

    def aplicar(self, imagen: np.ndarray) -> np.ndarray:
        return self.funcion(imagen, **self.params)


@dataclass
class ImagenProcesada:
    rgb: np.ndarray      # uint8 H×W×3, tras filtros y contraste
    color: np.ndarray    # uint8 H×W×3 en el espacio de color de la configuración
    gris: np.ndarray     # uint8 H×W, mayor = más manzana (salvo el gris estándar)


class Pipeline:
    """Configuración de preprocesado: pasos + espacio de color + tipo de gris.

    `gris` puede ser "estandar", "manzana", "ponderado" o "retroproyeccion".
    La retroproyección se aprende con `fit` sobre las imágenes de train.
    """

    def __init__(
        self,
        id: str,
        descripcion: str,
        pasos: list[Paso] | None = None,
        espacio_color: str = "RGB",
        gris: str = "estandar",
        bins: int = 32,
        peso_cr: float = 0.5,
    ):
        if pasos is None:
            pasos = []
        self.id = id
        self.descripcion = descripcion
        self.pasos = pasos
        self.espacio_color = espacio_color
        self.gris = gris
        self.bins = bins
        self.peso_cr = peso_cr
        self.retroproyeccion = None

    # --- parámetros -----------------------------------------------------------
    def params(self) -> dict[str, Any]:
        valores = {}
        for paso in self.pasos:
            for parametro, valor in paso.params.items():
                valores[paso.nombre + "__" + parametro] = valor
        if self.gris == "retroproyeccion":
            valores["retro__bins"] = self.bins
        if self.gris == "ponderado":
            valores["ponderado__peso_cr"] = self.peso_cr
        return valores

    def con_params(self, valores: dict[str, Any]) -> "Pipeline":
        """Copia de la configuración con algunos parámetros cambiados."""
        nueva = copy.deepcopy(self)
        nueva.retroproyeccion = None
        for clave, valor in valores.items():
            nombre_paso, parametro = clave.split("__")
            if nombre_paso == "retro" and nueva.gris == "retroproyeccion":
                nueva.bins = int(valor)
                continue
            if nombre_paso == "ponderado" and nueva.gris == "ponderado":
                nueva.peso_cr = float(valor)
                continue
            encontrado = False
            for paso in nueva.pasos:
                if paso.nombre == nombre_paso and parametro in paso.params:
                    paso.params[parametro] = valor
                    encontrado = True
            if not encontrado:
                raise KeyError(f"Parámetro desconocido en {self.id}: {clave}")
        return nueva

    def espacio_busqueda(self, trial: Any, prefijo: str = "pre") -> dict[str, Any]:
        """Propone valores para todos los parámetros con rango definido (E4)."""
        valores = {}
        for paso in self.pasos:
            if paso.nombre not in RANGOS:
                continue
            for parametro, rango in RANGOS[paso.nombre].items():
                clave = paso.nombre + "__" + parametro
                valores[clave] = sugerir(trial, prefijo + "_" + clave, rango)
        if self.gris == "retroproyeccion":
            for parametro, rango in RANGOS_RETROPROYECCION.items():
                clave = "retro__" + parametro
                valores[clave] = sugerir(trial, prefijo + "_" + clave, rango)
        if self.gris == "ponderado":
            for parametro, rango in RANGOS_PONDERADO.items():
                clave = "ponderado__" + parametro
                valores[clave] = sugerir(trial, prefijo + "_" + clave, rango)
        return valores

    # --- aplicación -----------------------------------------------------------
    def filtrar(self, imagen_rgb: np.ndarray) -> np.ndarray:
        for paso in self.pasos:
            imagen_rgb = paso.aplicar(imagen_rgb)
        return imagen_rgb

    def fit(self, imagenes_rgb: Sequence[np.ndarray], mascaras: Sequence[np.ndarray]) -> "Pipeline":
        """Aprende la retroproyección (P6) con las imágenes de train ya filtradas."""
        if self.gris == "retroproyeccion":
            filtradas = []
            for imagen in imagenes_rgb:
                filtradas.append(self.filtrar(imagen))
            self.retroproyeccion = HistogramBackprojection("YCrCb", (1, 2), self.bins)
            self.retroproyeccion.fit(filtradas, mascaras)
        return self

    def aplicar(self, imagen_rgb: np.ndarray) -> ImagenProcesada:
        rgb = self.filtrar(imagen_rgb)
        conversion = CONVERSIONES[self.espacio_color]
        if conversion is None:
            color = rgb
        else:
            color = cv2.cvtColor(rgb, conversion)

        if self.gris == "estandar":
            gris = gray_standard(rgb)
        elif self.gris == "manzana":
            gris = gray_cr_minus_cb(rgb)
        elif self.gris == "ponderado":
            ycrcb = cv2.cvtColor(rgb, cv2.COLOR_RGB2YCrCb).astype(np.float64)
            combinacion = self.peso_cr * ycrcb[:, :, 1] + (1.0 - self.peso_cr) * (255.0 - ycrcb[:, :, 2])
            gris = np.clip(np.round(combinacion), 0, 255).astype(np.uint8)
        elif self.gris == "retroproyeccion":
            if self.retroproyeccion is None:
                raise RuntimeError(f"{self.id}: llama a fit() antes de aplicar().")
            gris = self.retroproyeccion.transform(rgb)
        else:
            raise ValueError(f"Tipo de gris desconocido: {self.gris}")
        return ImagenProcesada(rgb=rgb, color=color, gris=gris)


# --- configuraciones con sus parámetros por defecto ------------------------------
def paso_bilateral() -> Paso:
    return Paso("bilateral", filtro_bilateral, {"d": 7, "sigma_color": 40.0, "sigma_espacio": 5.0})


def paso_clahe() -> Paso:
    return Paso("clahe", clahe, {"limite": 2.0, "rejilla": 8})


def configuraciones() -> dict[str, Pipeline]:
    """Configuraciones con parámetros por defecto: P0–P6 para la ablación (§6.1)
    y P7–P8, las configuraciones base de los modelos."""
    todas = {}
    todas["P0"] = Pipeline("P0", "Sin preprocesado (gris estándar)")
    todas["P1"] = Pipeline("P1", "Gaussiano", [Paso("gaussiano", filtro_gaussiano, {"k": 5, "sigma": 1.0})])
    todas["P2"] = Pipeline("P2", "Mediana", [Paso("mediana", filtro_mediana, {"k": 5})])
    todas["P3"] = Pipeline("P3", "Bilateral", [paso_bilateral()])
    todas["P4"] = Pipeline("P4", "Bilateral + CLAHE(L*)", [paso_bilateral(), paso_clahe()])
    todas["P5"] = Pipeline("P5", "Bilateral + CLAHE + Lab + gris de manzana (Cr + 255 − Cb)/2",
                           [paso_bilateral(), paso_clahe()], espacio_color="Lab", gris="manzana")
    todas["P6"] = Pipeline("P6", "Bilateral + CLAHE + Lab + retroproyección Cr–Cb",
                           [paso_bilateral(), paso_clahe()], espacio_color="Lab", gris="retroproyeccion")
    # Configuraciones base para los modelos: solo la transformación de color, sin filtros
    # ni CLAHE, que no aportan nada sobre el gris de manzana (notebook de preprocesado, §4)
    todas["P7"] = Pipeline("P7", "Lab + gris de manzana, sin filtros", espacio_color="Lab", gris="manzana")
    todas["P8"] = Pipeline("P8", "Lab + retroproyección Cr–Cb, sin filtros", espacio_color="Lab", gris="retroproyeccion")
    return todas


def filtros_robustez() -> dict[str, list[Paso]]:
    """Filtros sueltos, con parámetros por defecto, para el experimento de robustez al ruido."""
    filtros = {}
    filtros["ninguno"] = []
    filtros["media"] = [Paso("media", filtro_media, {"k": 3})]
    filtros["gaussiano"] = [Paso("gaussiano", filtro_gaussiano, {"k": 5, "sigma": 1.0})]
    filtros["mediana"] = [Paso("mediana", filtro_mediana, {"k": 3})]
    filtros["bilateral"] = [paso_bilateral()]
    return filtros

