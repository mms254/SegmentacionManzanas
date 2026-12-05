"""Configuraciones de preprocesado P0…P8.

Una configuración es una cadena de pasos `imagen RGB → imagen RGB` (filtros y
contraste) seguida de dos representaciones que usan los modelos:

- `color`: la imagen en el espacio de color de la configuración (RGB o Lab),
  para los modelos que trabajan con vectores de color.
- `gris`: un único canal uint8 para los modelos de un canal (umbralización).
  Puede ser el gris estándar, el "gris de manzana" (Cr + 255 − Cb)/2, el gris
  ponderado peso·Cr + (1 − peso)·(255 − Cb) o la retroproyección del
  histograma Cr–Cb aprendida en train (EDA, sección 6).
"""

import cv2

from src.preprocesado.color import Retroproyeccion, gris_estandar, gris_manzana, gris_ponderado
from src.preprocesado.contraste import clahe
from src.preprocesado.filtros import filtro_bilateral, filtro_gaussiano, filtro_media, filtro_mediana

# Rangos de búsqueda de Optuna (E4), por nombre de paso. Las ventanas están en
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


def sugerir(trial, nombre, rango):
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
    """Un paso de la cadena: un nombre, una función y sus parámetros."""

    def __init__(self, nombre, funcion, params=None):
        self.nombre = nombre
        self.funcion = funcion
        if params is None:
            params = {}
        self.params = params

    def aplicar(self, imagen):
        return self.funcion(imagen, **self.params)


class ImagenProcesada:
    """Lo que reciben los modelos: la imagen filtrada (`rgb`), en su espacio de color (`color`) y su `gris`."""

    def __init__(self, rgb, color, gris):
        self.rgb = rgb
        self.color = color
        self.gris = gris


class Pipeline:
    """Configuración de preprocesado: pasos + espacio de color + tipo de gris.

    `gris` puede ser "estandar", "manzana", "ponderado" o "retroproyeccion".
    La retroproyección se aprende con `fit` sobre las imágenes de train.
    """

    def __init__(self, id, descripcion, pasos=None, espacio_color="RGB", gris="estandar", bins=32, peso_cr=0.5):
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

    def filtrar(self, imagen_rgb):
        """Aplica los pasos (filtros, contraste) en orden."""
        for paso in self.pasos:
            imagen_rgb = paso.aplicar(imagen_rgb)
        return imagen_rgb

    def fit(self, imagenes_rgb, mascaras):
        """Aprende la retroproyección con las imágenes de train ya filtradas."""
        if self.gris == "retroproyeccion":
            filtradas = []
            for imagen in imagenes_rgb:
                filtradas.append(self.filtrar(imagen))
            self.retroproyeccion = Retroproyeccion("YCrCb", (1, 2), self.bins)
            self.retroproyeccion.fit(filtradas, mascaras)
        return self

    def aplicar(self, imagen_rgb):
        """Imagen filtrada, en su espacio de color y su canal gris."""
        rgb = self.filtrar(imagen_rgb)
        conversion = CONVERSIONES[self.espacio_color]
        if conversion is None:
            color = rgb
        else:
            color = cv2.cvtColor(rgb, conversion)

        if self.gris == "estandar":
            gris = gris_estandar(rgb)
        elif self.gris == "manzana":
            gris = gris_manzana(rgb)
        elif self.gris == "ponderado":
            gris = gris_ponderado(rgb, self.peso_cr)
        elif self.gris == "retroproyeccion":
            if self.retroproyeccion is None:
                raise RuntimeError(f"{self.id}: llama a fit() antes de aplicar().")
            gris = self.retroproyeccion.transform(rgb)
        else:
            raise ValueError(f"Tipo de gris desconocido: {self.gris}")
        return ImagenProcesada(rgb, color, gris)


# --- Configuraciones con sus parámetros por defecto ------------------------------
def paso_bilateral():
    return Paso("bilateral", filtro_bilateral, {"d": 7, "sigma_color": 40.0, "sigma_espacio": 5.0})


def paso_clahe():
    return Paso("clahe", clahe, {"limite": 2.0, "rejilla": 8})


def configuraciones():
    """P0–P6 para la ablación del notebook de preprocesado y P7–P8, las bases de los modelos."""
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
    # Bases para los modelos: solo la transformación de color, sin filtros ni CLAHE,
    # que no aportan nada sobre el gris de manzana (notebook de preprocesado, §4)
    todas["P7"] = Pipeline("P7", "Lab + gris de manzana, sin filtros", espacio_color="Lab", gris="manzana")
    todas["P8"] = Pipeline("P8", "Lab + retroproyección Cr–Cb, sin filtros", espacio_color="Lab", gris="retroproyeccion")
    return todas


def filtros_robustez():
    """Filtros sueltos, con parámetros por defecto, para el experimento de robustez al ruido."""
    filtros = {}
    filtros["ninguno"] = []
    filtros["media"] = [Paso("media", filtro_media, {"k": 3})]
    filtros["gaussiano"] = [Paso("gaussiano", filtro_gaussiano, {"k": 5, "sigma": 1.0})]
    filtros["mediana"] = [Paso("mediana", filtro_mediana, {"k": 3})]
    filtros["bilateral"] = [paso_bilateral()]
    return filtros
