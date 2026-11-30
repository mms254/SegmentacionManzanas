"""M2: agrupamiento K-means del color de cada imagen (`cv2.kmeans`).

Es un modelo **no supervisado**: no usa las máscaras. Para cada imagen:

1. Cada píxel se describe con los 3 canales de `imagen.color` (RGB en P0, Lab
   en P7), el gris del preprocesado multiplicado por `peso_gris` y,
   opcionalmente, su posición (x, y) multiplicada por `peso_espacial`, para que
   los grupos sean también compactos en la imagen.
2. K-means agrupa una muestra de `muestra_kmeans` píxeles en `k` grupos
   (inicialización k-means++, `intentos` repeticiones) y cada píxel de la
   imagen se asigna al centroide más cercano. Agrupar una muestra es mucho
   más rápido y da prácticamente los mismos centroides.
3. Los `grupos_manzana` grupos con mayor gris medio se consideran manzana (en
   P7, los de mayor gris de manzana; en P0, los más brillantes).

Puntuación de cada píxel, para las curvas ROC y PR:

    s = d_fondo / (d_manzana + d_fondo)

donde d_manzana es la distancia al centroide de manzana más cercano y d_fondo
al de fondo más cercano. Vale 1 sobre un centroide de manzana, 0 sobre uno de
fondo y 0,5 en la frontera, así que `umbral` = 0,5 equivale a asignar cada
píxel a su centroide más cercano.
"""

from __future__ import annotations

from typing import Any

import cv2
import numpy as np

from config import RANDOM_SEED
from src.modelos.base import ModeloBase


class KMeans(ModeloBase):
    nombre = "M2_kmeans"
    params_por_defecto: dict[str, Any] = {
        "k": 8,                 # con ≈ 4 % de manzana hacen falta bastantes grupos (ver el notebook de modelos)
        "peso_gris": 1.0,
        "peso_espacial": 0.0,
        "grupos_manzana": 1,
        "umbral": 0.5,
        "intentos": 3,
        "muestra_kmeans": 20000,
    }
    rangos = {
        "k": ("int", 2, 12, 1),
        "peso_gris": ("float", 0.0, 3.0, False),
        "peso_espacial": ("float", 0.0, 1.0, False),
        "grupos_manzana": ("int", 1, 3, 1),
        "umbral": ("float", 0.3, 0.9, False),
    }

    def __init__(self, params: dict | None = None, post_params: dict | None = None):
        super().__init__(params, post_params)
        self.ultima_imagen = None
        self.ultimo_mapa = None

    def caracteristicas(self, imagen) -> np.ndarray:
        """Una fila por píxel: color (3), gris ponderado y, si procede, posición ponderada."""
        alto, ancho = imagen.gris.shape
        columnas = [imagen.color.reshape(-1, 3).astype(np.float32)]
        gris = imagen.gris.reshape(-1, 1).astype(np.float32) * float(self.params["peso_gris"])
        columnas.append(gris)
        peso_espacial = float(self.params["peso_espacial"])
        if peso_espacial > 0:
            # Posición escalada a 0–255, como los canales de color
            filas, cols = np.mgrid[0:alto, 0:ancho]
            escala = 255.0 / max(alto, ancho)
            columnas.append((filas.reshape(-1, 1) * escala * peso_espacial).astype(np.float32))
            columnas.append((cols.reshape(-1, 1) * escala * peso_espacial).astype(np.float32))
        return np.hstack(columnas)

    def agrupar(self, x: np.ndarray) -> np.ndarray:
        """Centroides de K-means calculados con una muestra de píxeles."""
        generador = np.random.default_rng(RANDOM_SEED)
        tamano = min(int(self.params["muestra_kmeans"]), len(x))
        muestra = x[generador.choice(len(x), tamano, replace=False)]
        cv2.setRNGSeed(RANDOM_SEED)
        criterio = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 50, 0.5)
        _, _, centroides = cv2.kmeans(muestra, int(self.params["k"]), None, criterio,
                                      int(self.params["intentos"]), cv2.KMEANS_PP_CENTERS)
        return centroides

    def score_map(self, imagen) -> np.ndarray:
        # predict y la evaluación piden el mapa de la misma imagen: se guarda el último
        if imagen is self.ultima_imagen:
            return self.ultimo_mapa
        alto, ancho = imagen.gris.shape
        x = self.caracteristicas(imagen)
        centroides = self.agrupar(x)

        # Distancia de cada píxel a cada centroide (N×K)
        distancias = np.zeros((len(x), len(centroides)), dtype=np.float32)
        for grupo in range(len(centroides)):
            diferencia = x - centroides[grupo]
            distancias[:, grupo] = np.sqrt(np.sum(diferencia * diferencia, axis=1))

        # Grupos de manzana: los de mayor gris medio. Se mide con el gris de los
        # píxeles de cada grupo (no con el centroide, que depende de peso_gris).
        asignacion = np.argmin(distancias, axis=1)
        gris = imagen.gris.ravel().astype(np.float64)
        gris_medio = np.full(len(centroides), -1.0)
        for grupo in range(len(centroides)):
            del_grupo = asignacion == grupo
            if del_grupo.any():
                gris_medio[grupo] = gris[del_grupo].mean()
        orden = np.argsort(gris_medio)[::-1]
        grupos_manzana = int(min(self.params["grupos_manzana"], len(centroides) - 1))
        es_manzana = np.zeros(len(centroides), dtype=bool)
        es_manzana[orden[:grupos_manzana]] = True

        distancia_manzana = distancias[:, es_manzana].min(axis=1)
        distancia_fondo = distancias[:, ~es_manzana].min(axis=1)
        suma = distancia_manzana + distancia_fondo
        suma[suma == 0] = 1.0
        puntuacion = distancia_fondo / suma
        mapa = np.clip(np.round(puntuacion * 255.0), 0, 255).astype(np.uint8).reshape(alto, ancho)
        self.ultima_imagen = imagen
        self.ultimo_mapa = mapa
        return mapa

    def mascara_cruda(self, imagen) -> np.ndarray:
        return self.score_map(imagen) >= float(self.params["umbral"]) * 255.0
