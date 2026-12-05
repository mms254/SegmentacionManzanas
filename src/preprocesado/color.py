"""Canales de color y mapas de "gris de manzana".

Un "gris de manzana" es una imagen de un solo canal (uint8, 0–255) calculada a
partir del color, en la que la manzana sale clara y el fondo oscuro. El EDA mide
qué candidato separa mejor y el preprocesado reutiliza estas funciones.
"""

import cv2
import numpy as np

# Canales de cada espacio de color. "Matiz" es la distancia circular del matiz al rojo.
CANALES = {
    "RGB": ("R", "G", "B"),
    "HSV": ("H", "S", "V"),
    "Lab": ("L*", "a*", "b*"),
    "YCrCb": ("Y", "Cr", "Cb"),
    "Gris": ("Y",),
    "Matiz": ("dist_rojo",),
}


def lista_canales():
    """Parejas (espacio, canal) en el orden de CANALES."""
    lista = []
    for espacio, nombres in CANALES.items():
        for nombre in nombres:
            lista.append((espacio, nombre))
    return lista


ORDEN_CANALES = lista_canales()


def distancia_matiz_rojo(matiz):
    """Distancia angular del matiz al rojo, reescalada a 0–255.

    En OpenCV, H va de 0 a 179 y el rojo está en los dos extremos: un umbral
    sobre H en bruto parte las manzanas rojas en dos. La distancia circular
    min(H, 180 − H), entre 0 y 90, pone el rojo en 0 y el verde lejos.
    """
    matiz = np.asarray(matiz, dtype=np.int16)
    distancia = np.minimum(matiz, 180 - matiz)
    return np.round(distancia * (255.0 / 90.0)).astype(np.uint8)


def imagenes_canales(imagen_rgb):
    """Diccionario (espacio, canal) → imagen uint8 de un canal."""
    hsv = cv2.cvtColor(imagen_rgb, cv2.COLOR_RGB2HSV)
    convertidas = {
        "RGB": imagen_rgb,
        "HSV": hsv,
        "Lab": cv2.cvtColor(imagen_rgb, cv2.COLOR_RGB2LAB),
        "YCrCb": cv2.cvtColor(imagen_rgb, cv2.COLOR_RGB2YCrCb),
        "Gris": cv2.cvtColor(imagen_rgb, cv2.COLOR_RGB2GRAY),
        "Matiz": distancia_matiz_rojo(hsv[:, :, 0]),
    }
    canales = {}
    for espacio, nombres in CANALES.items():
        for indice in range(len(nombres)):
            if convertidas[espacio].ndim == 2:
                canales[(espacio, nombres[indice])] = convertidas[espacio]
            else:
                canales[(espacio, nombres[indice])] = convertidas[espacio][:, :, indice]
    return canales


# --- Candidatos fijos (sin aprendizaje) ------------------------------------------
# Todos devuelven uint8 con "mayor = más manzana", para compararlos con la misma
# métrica. Son transformaciones de intensidad sobre canales de color.

def a_lab(imagen_rgb):
    return cv2.cvtColor(imagen_rgb, cv2.COLOR_RGB2LAB)


def a_ycrcb(imagen_rgb):
    return cv2.cvtColor(imagen_rgb, cv2.COLOR_RGB2YCrCb)


def gris_estandar(imagen_rgb):
    return cv2.cvtColor(imagen_rgb, cv2.COLOR_RGB2GRAY)


def gris_cr(imagen_rgb):
    return a_ycrcb(imagen_rgb)[:, :, 1]


def gris_b(imagen_rgb):
    return a_lab(imagen_rgb)[:, :, 2]


def gris_cb_invertido(imagen_rgb):
    return 255 - a_ycrcb(imagen_rgb)[:, :, 2]


def gris_max_a_b(imagen_rgb):
    """max(a*, b*): cada variedad destaca en uno de los dos ejes de Lab."""
    lab = a_lab(imagen_rgb)
    return np.maximum(lab[:, :, 1], lab[:, :, 2])


def gris_manzana(imagen_rgb):
    """Gris de manzana (Cr + (255 − Cb)) / 2: rojo y amarillo lejos del azul y el verde a la vez."""
    ycrcb = a_ycrcb(imagen_rgb).astype(np.uint16)
    return ((ycrcb[:, :, 1] + (255 - ycrcb[:, :, 2])) // 2).astype(np.uint8)


def gris_ponderado(imagen_rgb, peso_cr):
    """peso·Cr + (1 − peso)·(255 − Cb). Con peso = 0,5 es (casi) el gris de manzana."""
    ycrcb = a_ycrcb(imagen_rgb).astype(np.float64)
    combinacion = peso_cr * ycrcb[:, :, 1] + (1.0 - peso_cr) * (255.0 - ycrcb[:, :, 2])
    return np.clip(np.round(combinacion), 0, 255).astype(np.uint8)


def gris_matiz_rojo(imagen_rgb):
    """Matiz cercano al rojo o al amarillo = claro (255 − distancia circular al rojo)."""
    matiz = cv2.cvtColor(imagen_rgb, cv2.COLOR_RGB2HSV)[:, :, 0]
    return 255 - distancia_matiz_rojo(matiz)


CANDIDATOS_FIJOS = {
    "Gris estándar Y": gris_estandar,
    "Cr (YCrCb)": gris_cr,
    "b* (Lab)": gris_b,
    "255 − Cb (YCrCb)": gris_cb_invertido,
    "max(a*, b*)": gris_max_a_b,
    "(Cr + 255 − Cb) / 2": gris_manzana,
    "Matiz cercano al rojo": gris_matiz_rojo,
}


# --- Candidato aprendido: retroproyección del histograma -------------------------

CONVERSIONES = {
    "Lab": cv2.COLOR_RGB2LAB,
    "HSV": cv2.COLOR_RGB2HSV,
    "YCrCb": cv2.COLOR_RGB2YCrCb,
}


class Retroproyeccion:
    """Gris de manzana = P(manzana | color), leído de histogramas 2D normalizados.

    `fit` acumula, en las imágenes de entrenamiento, el histograma 2D de dos
    canales de los píxeles de manzana y el de los de fondo (cv2.calcHist con la
    máscara). Cada uno se normaliza (el histograma normalizado se interpreta
    como probabilidad) y se combinan con probabilidades a priori iguales:

        P(manzana | c) = h_manzana(c) / (h_manzana(c) + h_fondo(c))

    `transform` aplica cv2.calcBackProject: cada píxel recibe el valor de su
    celda, escalado a 0–255. Los colores no vistos en train quedan a 0.
    """

    def __init__(self, espacio_color="Lab", canales=(1, 2), bins=32):
        self.espacio_color = espacio_color
        self.canales = list(canales)
        self.bins = int(bins)
        # Rango de cada canal: H de HSV va de 0 a 179 y el resto de 0 a 255
        self.rangos = []
        for canal in self.canales:
            if espacio_color == "HSV" and canal == 0:
                self.rangos.extend([0, 180])
            else:
                self.rangos.extend([0, 256])
        self.probabilidad = None

    def fit(self, imagenes_rgb, mascaras):
        """Acumula los histogramas 2D de manzana y de fondo de las imágenes de entrenamiento."""
        tamano = [self.bins, self.bins]
        manzana = np.zeros(tamano, dtype=np.float64)
        fondo = np.zeros(tamano, dtype=np.float64)
        for imagen_rgb, mascara in zip(imagenes_rgb, mascaras):
            convertida = cv2.cvtColor(imagen_rgb, CONVERSIONES[self.espacio_color])
            mascara = np.asarray(mascara, dtype=bool).astype(np.uint8)
            manzana += cv2.calcHist([convertida], self.canales, mascara, tamano, self.rangos)
            fondo += cv2.calcHist([convertida], self.canales, 1 - mascara, tamano, self.rangos)
        if manzana.sum() == 0 or fondo.sum() == 0:
            raise ValueError("El entrenamiento necesita píxeles de manzana y de fondo.")
        manzana /= manzana.sum()
        fondo /= fondo.sum()
        total = manzana + fondo
        self.probabilidad = np.divide(manzana, total, out=np.zeros_like(manzana), where=total > 0)
        return self

    def transform(self, imagen_rgb):
        """Sustituye cada píxel por P(manzana | color), escalada a 0–255."""
        if self.probabilidad is None:
            raise RuntimeError("Llama a fit() antes de transform().")
        convertida = cv2.cvtColor(imagen_rgb, CONVERSIONES[self.espacio_color])
        tabla = (self.probabilidad * 255.0).astype(np.float32)
        return cv2.calcBackProject([convertida], self.canales, tabla, self.rangos, 1)

    def __call__(self, imagen_rgb):
        # Así se puede usar igual que los candidatos fijos: retroproyeccion(imagen)
        return self.transform(imagen_rgb)


CANDIDATOS_APRENDIDOS = {
    "Retroproyección a*–b* (Lab)": {"espacio_color": "Lab", "canales": (1, 2)},
    "Retroproyección H–S (HSV)": {"espacio_color": "HSV", "canales": (0, 1)},
    "Retroproyección Cr–Cb (YCrCb)": {"espacio_color": "YCrCb", "canales": (1, 2)},
}
