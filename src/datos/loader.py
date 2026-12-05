"""Carga del dataset y reparto en pliegues para la validación cruzada.

Las imágenes se guardan en RGB y las máscaras como booleanas (manzana = True).
La primera vez cada imagen se guarda también en `.cache/` como .npy, porque
decodificar los PNG cada vez es lento.
"""

import cv2
import numpy as np

from config import CACHE_DIR, DATASET_DIR, N_FOLDS, RANDOM_SEED, YELLOW_IMAGE_MAX_INDEX


class Dato:
    """Una imagen del dataset con su máscara y su variedad ("amarilla" o "roja")."""

    def __init__(self, id_imagen, imagen, mascara, variedad):
        self.id_imagen = id_imagen
        self.imagen = imagen
        self.mascara = mascara
        self.variedad = variedad


class Pliegue:
    """Un pliegue de la validación cruzada: identificadores de entrenamiento y de validación."""

    def __init__(self, entrenamiento, validacion):
        self.entrenamiento = entrenamiento
        self.validacion = validacion


def leer_imagen(ruta, modo):
    """Lee una imagen con OpenCV en el modo indicado (color o gris)."""
    # np.fromfile + imdecode funciona también con rutas con tildes en Windows
    imagen = cv2.imdecode(np.fromfile(ruta, dtype=np.uint8), modo)
    if imagen is None:
        raise ValueError(f"No se pudo leer la imagen {ruta}")
    return imagen


def leer_con_cache(ruta, ruta_cache, modo):
    """Lee la imagen del .npy de la caché si existe; si no, la decodifica (en RGB si es en color) y la guarda."""
    if ruta_cache.is_file():
        return np.load(ruta_cache)
    imagen = leer_imagen(ruta, modo)
    if modo == cv2.IMREAD_COLOR:
        imagen = cv2.cvtColor(imagen, cv2.COLOR_BGR2RGB)
    ruta_cache.parent.mkdir(parents=True, exist_ok=True)
    np.save(ruta_cache, imagen)
    return imagen


def variedad_de(id_imagen):
    """img_000–img_065 son amarillas y el resto rojas (ver config.py)."""
    numero = int(id_imagen.split("_")[-1])
    if numero <= YELLOW_IMAGE_MAX_INDEX:
        return "amarilla"
    return "roja"


def cargar_dataset(carpeta=DATASET_DIR, carpeta_cache=CACHE_DIR):
    """Lista de `Dato`, ordenada por identificador."""
    rutas = sorted((carpeta / "imagenes").glob("*.png"))
    if len(rutas) == 0:
        raise FileNotFoundError(f"No hay imágenes en {carpeta / 'imagenes'}")
    datos = []
    for ruta in rutas:
        id_imagen = ruta.stem
        ruta_mascara = carpeta / "mascaras" / ruta.name
        if not ruta_mascara.is_file():
            raise FileNotFoundError(f"Falta la máscara de {id_imagen}")
        imagen = leer_con_cache(ruta, carpeta_cache / "imagenes" / (id_imagen + ".npy"), cv2.IMREAD_COLOR)
        mascara = leer_con_cache(ruta_mascara, carpeta_cache / "mascaras" / (id_imagen + ".npy"), cv2.IMREAD_GRAYSCALE)
        datos.append(Dato(id_imagen, imagen, mascara > 127, variedad_de(id_imagen)))
    return datos


def pliegues_estratificados(datos, n_pliegues=N_FOLDS, semilla=RANDOM_SEED):
    """Validación cruzada de k pliegues, por imagen y estratificada por variedad.

    Cada imagen aparece exactamente una vez en validación. Dentro de cada
    variedad las imágenes se barajan (semilla fija) y se reparten en orden entre
    los pliegues; la variedad siguiente empieza en el pliegue donde terminó la
    anterior, así los pliegues quedan del mismo tamaño (66 + 34 → 5 × 20, con
    13–14 amarillas y 6–7 rojas en cada uno).
    """
    por_variedad = {}
    for dato in datos:
        if dato.variedad not in por_variedad:
            por_variedad[dato.variedad] = []
        por_variedad[dato.variedad].append(dato.id_imagen)

    generador = np.random.default_rng(semilla)
    validacion = []
    for _ in range(n_pliegues):
        validacion.append([])
    siguiente = 0
    for variedad in sorted(por_variedad):
        barajadas = generador.permutation(np.asarray(sorted(por_variedad[variedad])))
        for id_imagen in barajadas.tolist():
            validacion[siguiente].append(id_imagen)
            siguiente = (siguiente + 1) % n_pliegues

    todas = []
    for dato in datos:
        todas.append(dato.id_imagen)
    todas.sort()
    pliegues = []
    for ids_validacion in validacion:
        entrenamiento = []
        for id_imagen in todas:
            if id_imagen not in ids_validacion:
                entrenamiento.append(id_imagen)
        pliegues.append(Pliegue(tuple(entrenamiento), tuple(sorted(ids_validacion))))
    return pliegues
