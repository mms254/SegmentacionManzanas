"""Registro de modelos: nombre corto → clase. Cada modelo nuevo se añade aquí."""

from src.modelos.m1_umbralizacion import Umbralizacion
from src.modelos.m2_kmeans import KMeans
from src.modelos.m3_gmm import GMM
from src.modelos.m4_meanshift import MeanShift
from src.modelos.m5_knn import KNN
from src.modelos.m6_svm import SVM
from src.modelos.m7_random_forest import RandomForest

MODELOS = {
    "m1": Umbralizacion,
    "m2": KMeans,
    "m3": GMM,
    "m4": MeanShift,
    "m5": KNN,
    "m6": SVM,
    "m7": RandomForest,
}
