"""M5: K vecinos más cercanos (KNN) por píxel, con `cv2.ml.KNearest`.

Es un modelo **supervisado por píxel**: toda la preparación (muestreo de
píxeles balanceado, vector de características estandarizado, calibración del
umbral y mapa de puntuación) la hace `ModeloPorPixel` (src/modelos/por_pixel.py).
Aquí solo se define cómo se entrena y cómo se puntúa un píxel.

Cómo funciona
-------------
- `entrenar`: KNN no aprende ningún parámetro; guarda los N píxeles de
  entrenamiento (N ≈ 2 · `pixeles_por_clase` · nº de imágenes) con su etiqueta
  (1 manzana, 0 fondo). Se usa búsqueda exacta (`KNEAREST_BRUTE_FORCE`) y la
  distancia euclídea sobre las características ya estandarizadas, por eso la
  estandarización es imprescindible: sin ella dominaría la de mayor rango.
- `probabilidad`: para cada píxel se buscan sus `k` vecinos más cercanos y la
  puntuación es la **fracción de vecinos que son manzana** (entre 0 y 1). Si
  `ponderar` es True, cada vecino pesa 1 / distancia, así que los más cercanos
  cuentan más.

Hiperparámetros (ESQUEMA_PROYECTO.md, M5)
-----------------------------------------
- `k`: pocos vecinos dan fronteras irregulares (ruido); muchos las suavizan.
  Se prueban solo valores impares para evitar empates.
- `ponderar`: voto uniforme o ponderado por distancia.
- `pixeles_por_clase`: tamaño de la muestra de entrenamiento. KNN es el modelo
  más caro de predecir (compara cada píxel con las N muestras), así que
  este parámetro controla directamente el tiempo.
- Heredados: ventanas y `usar_textura` (tipo de característica), umbral.

Coste
-----
KNN compara cada píxel con todas las muestras de entrenamiento (búsqueda exacta;
el kd-tree de OpenCV resultó más lento con 8 características). Con 300 píxeles
por clase (≈ 48 000 muestras) una imagen tardaba ≈ 4 s incluso prediciendo uno de
cada dos píxeles por eje; por eso el valor por defecto es 100 píxeles por clase
(≈ 16 000 muestras) y `paso_prediccion` = 2 (el mapa se interpola). El coste
sigue siendo proporcional al nº de muestras, así que conviene dar a Optuna
menos intentos que a los otros modelos. La predicción se hace por bloques para
no gastar memoria.
"""

from __future__ import annotations

import cv2
import numpy as np

from src.modelos.por_pixel import PARAMS_COMUNES, RANGOS_COMUNES, ModeloPorPixel, combinar

TAMANO_BLOQUE = 20000        # píxeles que se buscan a la vez en findNearest
EPSILON_DISTANCIA = 1e-3     # evita dividir por 0 si un vecino coincide exactamente


class KNN(ModeloPorPixel):
    nombre = "M5_knn"
    params_por_defecto = combinar(PARAMS_COMUNES, {
        "k": 15,
        "ponderar": False,
        "pixeles_por_clase": 100,
        "paso_prediccion": 2,
    })
    rangos = combinar(RANGOS_COMUNES, {
        "k": ("int", 3, 51, 2),
        "ponderar": ("cat", (False, True)),
        "pixeles_por_clase": ("int", 50, 300, 50),
    })

    def __init__(self, params: dict | None = None, post_params: dict | None = None):
        super().__init__(params, post_params)
        self.vecinos = None
        self.k_efectivo = None

    def entrenar(self, x: np.ndarray, y: np.ndarray) -> None:
        self.vecinos = cv2.ml.KNearest_create()
        self.vecinos.setAlgorithmType(cv2.ml.KNEAREST_BRUTE_FORCE)
        self.vecinos.setIsClassifier(True)
        self.vecinos.train(np.ascontiguousarray(x, dtype=np.float32), cv2.ml.ROW_SAMPLE, y.astype(np.int32))
        # No se pueden pedir más vecinos que muestras de entrenamiento
        self.k_efectivo = int(min(int(self.params["k"]), len(x)))

    def probabilidad(self, x: np.ndarray) -> np.ndarray:
        if self.vecinos is None:
            raise RuntimeError(f"{self.nombre}: llama a fit() antes de predecir.")
        resultado = np.empty(len(x), dtype=np.float32)
        for inicio in range(0, len(x), TAMANO_BLOQUE):
            bloque = np.ascontiguousarray(x[inicio:inicio + TAMANO_BLOQUE], dtype=np.float32)
            _, _, etiquetas, distancias = self.vecinos.findNearest(bloque, self.k_efectivo)
            if self.params["ponderar"]:
                # findNearest devuelve distancias al cuadrado (L2²)
                pesos = 1.0 / (np.sqrt(distancias) + EPSILON_DISTANCIA)
                fraccion = np.sum(etiquetas * pesos, axis=1) / np.sum(pesos, axis=1)
            else:
                fraccion = etiquetas.mean(axis=1)
            resultado[inicio:inicio + len(bloque)] = fraccion
        return np.clip(resultado, 0.0, 1.0)
