"""Registro de modelos: nombre corto → clase. Cada modelo nuevo se añade aquí."""

from src.modelos.m1_umbralizacion import Umbralizacion
from src.modelos.m2_kmeans import KMeans

MODELOS = {
    "m1": Umbralizacion,
    "m2": KMeans,
}
