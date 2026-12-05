# Esquema del proyecto: segmentación de manzanas

Grupo: María Mestre Sánchez, Elena Fernández Cebrián y Alejandro Operé Sirvent.

Este documento empezó como el plan de trabajo previo a la implementación. Lo hemos actualizado para que describa el
proyecto tal como ha quedado: qué se hizo en cada fase, qué se descartó y por qué. Los detalles y los resultados están
en los notebooks de `experimentos/` y en la memoria; el README explica cómo reproducirlo todo.

## 0. El problema

| Aspecto | Observación sobre `dataset_manzanas/` | Consecuencia de diseño |
|---|---|---|
| Tarea | 100 imágenes RGB con su máscara binaria | Segmentación binaria a nivel de píxel (manzana o fondo) |
| Tamaño | 720×1280 (vertical), todas iguales | Se trabaja a escala 0,5 para ajustar más rápido y se evalúa a resolución original |
| Desbalanceo | Entre un 0,2 % y un 10 % de píxeles de manzana por imagen (≈ 4 % de media) | La *accuracy* engaña (0,96 marcándolo todo como fondo); métricas principales: F1, IoU, MCC y PR-AUC |
| Variedades | 66 imágenes de manzanas amarillo-verdosas (`img_000`–`img_065`) y 34 de rojas (`img_066`–`img_099`), comprobado con el color de las máscaras | El color es la clave, y los pliegues se estratifican por variedad |
| Test | 30 imágenes nuevas en `manzanas_test_set/`, todas de manzanas rojas | Se evalúa una sola vez al final |

Restricciones del proyecto: técnicas tradicionales de visión por computador, sin redes neuronales profundas; sin
scikit-learn ni SciPy (todo con OpenCV, incluido `cv2.ml`, y NumPy); hiperparámetros ajustados con Optuna.

## 1. Pipeline

```
imágenes ─► carga y pliegues ─► preprocesado ─► modelo (M1–M7) ─► umbral ─► postprocesado ─► métricas
+ máscaras   5 pliegues 80/20    filtro y gamma   mapa de           calibrado,   apertura, cierre,   píxel, curvas,
             por imagen,         opcionales,      puntuación 0–255  fijo, Otsu…  huecos, área,       objeto, tiempo,
             estratificados      gris de manzana                                 forma               Wilcoxon
                                        ▲                 ▲                            ▲
                                        └──────── Optuna (E3 y E4): F1 medio de los 5 pliegues ┘
```

Regla de evaluación: Optuna ajusta con la validación cruzada de 5 pliegues; al final cada modelo se reentrena con las
100 imágenes con su mejor configuración y el test externo se evalúa una sola vez, sin cambiar nada a la vista del
resultado.

## 2. Fase 0: datos y análisis exploratorio (`experimentos/eda.ipynb`)

- `src/datos/loader.py`: carga las imágenes (BGR → RGB) y las máscaras (umbral de 127), con caché `.npy`, y reparte las
  100 imágenes en 5 pliegues de 20 por imagen, estratificados por variedad y con semilla fija.
- El EDA mide lo que justifica cada decisión posterior: qué canal de color separa la manzana del fondo (la información
  está en la crominancia y no en el brillo), qué gris de manzana funciona mejor ((Cr + 255 − Cb)/2), si la textura
  aporta algo donde el color falla (la retroproyección LBP sí), el tamaño y la forma de las manzanas, la iluminación y
  el ruido (muy variable la primera, bajo el segundo) y si las anotaciones están completas (solo cubren el árbol de
  delante).

## 3. Fase 1: preprocesado y postprocesado (`experimentos/preprocesado.ipynb`)

- Filtros (`filtros.py`): media, gaussiano, mediana y bilateral. Contraste (`contraste.py`): gamma, logaritmo,
  ecualización y CLAHE, siempre sobre la luminosidad L\*. Color (`color.py`): canales, gris de manzana, gris ponderado y
  retroproyección del histograma 2D.
- Configuraciones (`pipelines.py`): P0–P6 para la ablación (sin preprocesado, gaussiano, mediana, bilateral, bilateral
  con CLAHE, y estas con el gris de manzana o la retroproyección) y las bases de los modelos, P7 (gris de manzana) y P8
  (retroproyección Cr–Cb), sin filtros, porque los filtros y CLAHE no aportan nada sobre el gris de manzana.
- Postprocesado (`postprocesado.py`): apertura, cierre, relleno de huecos interiores (las manzanas amarillas
  sobreexpuestas salen como anillos), filtro de componentes por área y circularidad, y watershed para separar manzanas.
- También se estudian los pesos de Cr y Cb (el óptimo es 0,5, el gris de manzana) y la robustez de cada filtro frente a
  ruido artificial (la mediana para la sal y pimienta; la media y la gaussiana para el ruido gaussiano).
- Descartado: el filtro de Kalman, pensado para secuencias temporales y no para imágenes estáticas.

## 4. Fase 2: modelos (`src/modelos/`, `experimentos/modelos.ipynb`)

Todos comparten la interfaz de `base.py`: `fit(imagenes, mascaras)`, `score_map(imagen)` (mapa 0–255, mayor = más
manzana), `mascara_cruda(mapa)` y `predecir(imagen)`, que devuelve la máscara postprocesada y el mapa.

| # | Fichero | Técnica | Puntuación de un píxel |
|---|---|---|---|
| M1 | `m1_umbralizacion.py` | Umbral calibrado, fijo, Otsu, iterativo, multi-Otsu, media local, Niblack o Sauvola | El propio gris |
| M2 | `m2_kmeans.py` | K-means (`cv2.kmeans`) por imagen sobre color, gris y posición | Distancia al grupo de manzana frente al de fondo |
| M3 | `m3_gmm.py` | Dos mezclas de gaussianas (`cv2.ml.EM`), una por clase | Razón de verosimilitudes |
| M4 | `m4_meanshift.py` | Mean Shift (`cv2.pyrMeanShiftFiltering`) y regiones por moda | Gris medio de su región |
| M5 | `m5_knn.py` | KNN (`cv2.ml.KNearest`) | Fracción de vecinos que son manzana |
| M6 | `m6_svm.py` | SVM con núcleo RBF o lineal (`cv2.ml.SVM`) | Sigmoide de la distancia al hiperplano |
| M7 | `m7_random_forest.py` | Random Forest (`cv2.ml.RTrees`) | Fracción de árboles que votan manzana |

M3, M5, M6 y M7 heredan de `por_pixel.py`: 8 características por píxel (`caracteristicas/vector.py`: 3 canales de color,
gris, gris medio local, desviación local, Sobel y retroproyección LBP), estandarizadas, con el mismo número de píxeles de
manzana que de fondo por imagen y el umbral calibrado tras entrenar.

Descartado: el modelo M8 con la transformada de Hough de círculos, que estaba previsto como opcional y no dio tiempo a
hacer.

## 5. Fase 3: métricas (`src/metricas/`)

- Píxel (`pixel.py`): matriz de confusión, F1/Dice, IoU, MCC, precisión, recall, especificidad, *balanced accuracy* y κ
  de Cohen. En cada pliegue se suma la matriz de confusión de sus 20 imágenes; se da la media y la desviación de los 5
  pliegues y el F1 por variedad.
- Curvas (`curvas.py`): ROC y precisión-recall exactas a partir de histogramas de 256 niveles, ROC-AUC, PR-AUC y umbral
  de mejor F1, fuera de pliegue.
- Objeto (`objeto.py`, `deteccion.py`, `experimentos/metricas_objeto.ipynb`): medidas de forma de cada componente,
  emparejamiento de manzanas por IoU ≥ 0,5 (con componentes conexas; watershed como variante), precisión, recall y F1
  de manzanas, error de conteo, distancia de Hausdorff y sensibilidad al umbral de IoU.
- Tiempo de predicción por imagen.
- Comparación estadística (`estadistica.py`, `experimentos/estadistica.ipynb`): test de rangos con signo de Wilcoxon
  sobre el F1 por imagen, con corrección de Holm.
- Descartados: el HD95 (damos la distancia de Hausdorff media de las parejas) y las métricas internas de agrupamiento
  (silueta, Davies-Bouldin), porque la K de K-means la ajusta Optuna con el F1.

## 6. Diseño experimental

- Ablación del preprocesado con M1 (P0–P8) en `preprocesado.ipynb`.
- Cuatro experimentos por modelo (`src/experimentos.py`):

| Exp. | Preprocesado | Hiperparámetros |
|---|---|---|
| E1 | P0 (gris estándar, sin filtros) | Por defecto |
| E2 | P7 (gris de manzana) | Por defecto |
| E3 | P0 | Optuna (modelo y postprocesado) |
| E4 | Lo elige Optuna (gris, filtro, gamma) | Optuna (preprocesado, modelo y postprocesado) |

- Optuna: muestreador TPE con semilla fija, poda por la mediana tras cada pliegue y 40 intentos por experimento. El
  primer intento es una configuración de referencia y E4 prueba además la mejor de E3. Las búsquedas se guardan en
  `resultados/modelos/optuna/<modelo>.db` y no se repiten al volver a ejecutar.
- Evaluación final: métricas por objeto en validación cruzada (`metricas_objeto.ipynb`), test externo (`test.ipynb`) y
  comparación estadística (`estadistica.ipynb`).
- Descartado: repetir los modelos con varias semillas; la variabilidad se mide con los 5 pliegues y con el test de
  Wilcoxon.

## 7. Estructura del repositorio

```
SegmentacionManzanas/
├── config.py                  # rutas, semilla, pliegues, escala y número de intentos de Optuna
├── requirements.txt
├── README.md                  # cómo instalar y reproducir cada notebook
├── src/
│   ├── datos/loader.py        # carga, caché y pliegues estratificados
│   ├── preprocesado/          # color, contraste, filtros, ruido, configuraciones P0–P8 y postprocesado
│   ├── caracteristicas/       # textura (LBP, Sobel, desviación local) y vector de características por píxel
│   ├── modelos/               # base.py, por_pixel.py y M1–M7
│   ├── metricas/              # píxel, curvas, objeto, detección por manzana y estadística
│   ├── evaluacion.py          # validación cruzada
│   ├── experimentos.py        # E1–E4 y búsquedas de Optuna
│   ├── test_externo.py        # evaluación final en el test
│   └── visualizacion/tablas.py
├── experimentos/              # eda, preprocesado, modelos, metricas_objeto, test y estadistica (.ipynb)
└── resultados/                # una carpeta por notebook con sus tablas y figuras; búsquedas en modelos/optuna/
```

Fuera del repositorio (en el `.gitignore`) quedan los datos, las pruebas de `tests/` y la carpeta de la memoria
(`Informe_Segmentacion_Manzanas/`, en LaTeX con la plantilla ACL, cuyas figuras genera `figuras/generar_figuras.py`).