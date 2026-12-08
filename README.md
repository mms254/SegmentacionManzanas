# Segmentación clásica de manzanas

Segmentación de manzanas en imágenes de huerto con técnicas tradicionales de
procesamiento de imagen y aprendizaje clásico, sin redes neuronales profundas.

Repositorio: <https://github.com/mms254/SegmentacionManzanas>

## Resultados destacados

| Criterio | Modelo | F1 |
|---|---|---:|
| Validación cruzada, píxel (E4) | M7 Random Forest | 0,756 |
| Test externo, píxel | M3 GMM | 0,520 |
| Validación cruzada, manzana (IoU ≥ 0,5) | M5 KNN | 0,571 |

El mejor modelo depende de la medida y del conjunto. El resultado de
validación cruzada no predice necesariamente cuál generalizará mejor al test
externo.

## Fase 0: datos, métricas y EDA

El loader de `src/datos/loader.py` empareja imágenes y máscaras por nombre,
convierte las imágenes BGR de OpenCV a RGB, binariza las máscaras con el umbral
`>127` y guarda una caché local `.npy` en `.cache/`.
El test externo contiene 30 imágenes nuevas en `manzanas_test_set/`, separadas
del conjunto de desarrollo. Las 100 imágenes de desarrollo se evalúan con
validación cruzada de 5 pliegues (`pliegues_estratificados`, `N_FOLDS = 5` en
`config.py`): 5 pliegues de 20 imágenes, por imagen, estratificados por
variedad y con semilla fija. Cada imagen se valida una sola vez y cada pliegue
tiene 13–14 amarillas y 6–7 rojas.
`img_000`–`img_065` son amarillas (66) y `img_066`–`img_099` rojas (34),
comprobado midiendo el color de las máscaras.

- `src/metricas/pixel.py`: F1/Dice, IoU, MCC, balanced accuracy, kappa de Cohen
  y tasas de confusión, en NumPy y sin scikit-learn.
- `src/metricas/curvas.py`: ROC, Precision-Recall, ROC-AUC y Average Precision
  exactas a partir de histogramas de puntuación (mapas uint8).
- `src/metricas/objeto.py`: componentes conexas con área, radio, circularidad y
  solidez normalizadas respecto a un disco digital (métricas por manzana).
- `src/preprocesado/color.py`: canales de color, distancia circular del matiz al
  rojo, candidatos a "gris de manzana" y retroproyección del histograma 2D,
  que reutiliza el preprocesado.
- `src/caracteristicas/textura.py`: desviación local, Sobel, Laplaciana de la
  Gaussiana, LBP, contraste LBP y retroproyección de códigos LBP. Los modelos
  supervisados usan la desviación local, Sobel y la retroproyección LBP.
- `src/preprocesado/ruido.py`: estimación de ruido (gaussiano y sal y pimienta) y
  simulación de ruido para el experimento de robustez.

## Entorno de ejecución

Se necesita Python 3.10 o posterior (NumPy ≥ 2.0). En Windows, crea y activa el
entorno virtual con:

```powershell
py -3.12 -m venv .venv-project
.\.venv-project\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python -m ipykernel install --sys-prefix --name segmentacion-manzanas --display-name "Python (segmentacion-manzanas)"
```

El último comando registra el entorno como kernel de Jupyter dentro del propio
`.venv-project` (no toca la configuración global); el notebook lo usa por nombre.

## Análisis exploratorio (EDA)

Todo el EDA está en un único notebook, [`experimentos/eda.ipynb`](./experimentos/eda.ipynb),
que explica y justifica cada paso y termina con una tabla de decisiones para el
preprocesado, los modelos y las métricas. El análisis descriptivo usa las 100
imágenes y las comparaciones que aprenden usan la validación cruzada. Para
abrirlo, selecciona el kernel *Python (segmentacion-manzanas)*; para volver a
ejecutarlo entero desde la terminal (≈4 min):

```powershell
.\.venv-project\Scripts\jupyter-nbconvert.exe --to notebook --execute --inplace experimentos/eda.ipynb
```

Secciones: verificación del dataset · variedades · validación cruzada · desbalanceo ·
separabilidad de canales por variedad · candidatos a "gris de manzana" ·
textura (LBP, Sobel, desviación local) · tamaño y forma de las manzanas (y elección de la escala de trabajo) · iluminación, sobreexposición y ruido ·
anotaciones incompletas · conclusiones. Las figuras y tablas se guardan también
en `resultados/eda/` para la memoria.

Los datos no se incluyen en la entrega. El dataset debe estar en
`dataset_manzanas/` y el test externo en `manzanas_test_set/`, los dos dentro
de la carpeta del proyecto (junto a `config.py`) y con las subcarpetas
`imagenes/` y `mascaras/`.

Para cargar el dataset y recorrer los pliegues desde Python:

```python
from src.datos.loader import cargar_dataset, pliegues_estratificados

datos = cargar_dataset()
for pliegue in pliegues_estratificados(datos):
    print(len(pliegue.entrenamiento), len(pliegue.validacion))   # 80 20
```

## Fase 1: preprocesado, postprocesado y primer modelo

- `src/preprocesado/filtros.py`: media, gaussiano, mediana y bilateral.
- `src/preprocesado/contraste.py`: gamma, transformada logarítmica,
  ecualización y CLAHE, siempre sobre la luminosidad para no alterar el color.
- `src/preprocesado/pipelines.py`: configuraciones P0–P6 de la ablación y las
  configuraciones base de los modelos, sin filtros: P7 (gris de manzana, por
  defecto) y P8 (retroproyección Cr–Cb). Cada una entrega
  `rgb`, `color` (RGB o Lab) y `gris` (gris estándar en P0–P4, gris de manzana
  en P5, retroproyección Cr–Cb aprendida en P6). En E4, Optuna elige el
  preprocesado con `proponer_preprocesado` (`src/experimentos.py`).
- `src/preprocesado/postprocesado.py`: apertura, cierre, relleno de huecos
  interiores, filtro de componentes por área y circularidad, y watershed para
  separar manzanas.
- `src/modelos/base.py`: interfaz común (`fit`, `score_map`, `mascara_cruda`,
  `predecir`, `espacio_busqueda`). `src/modelos/m1_umbralizacion.py`: umbral
  calibrado en train, fijo, Otsu, iterativo, multi-Otsu, adaptativo, Niblack y
  Sauvola.
- `src/evaluacion.py`: `validacion_cruzada(pipeline, modelo, muestras, pliegues)`
  ajusta en las 80 imágenes de cada pliegue y mide en sus 20 de validación. Trabaja
  a escala 0,5 y evalúa a resolución original; da F1, IoU, MCC, precisión y
  recall (media ± desviación de los pliegues), F1 por variedad y ROC-AUC/PR-AUC
  fuera de pliegue.

Los experimentos de esta fase están en el notebook
[`experimentos/preprocesado.ipynb`](./experimentos/preprocesado.ipynb), que
explica y justifica cada paso: ablación P0–P6 con M1, aporte de cada paso al
gris de manzana (de donde salen P7 y P8), transformaciones de contraste, pesos
de Cr y Cb, efecto del postprocesado y robustez de los filtros al ruido
sintético. Las tablas (CSV y Markdown) y figuras se guardan en
`resultados/preprocesado/`. Para ejecutarlo desde la terminal (≈5 min):

```powershell
.\.venv-project\Scripts\jupyter-nbconvert.exe --to notebook --execute --inplace experimentos/preprocesado.ipynb
```

## Fase 2: modelos y experimentos E1–E4

`src/experimentos.py` ejecuta los cuatro experimentos de cada modelo con la
validación cruzada de 5 pliegues:

| Experimento | Preprocesado | Hiperparámetros |
|---|---|---|
| E1 | P0 (gris estándar) | por defecto |
| E2 | P7 (gris de manzana) | por defecto |
| E3 | P0 | Optuna (modelo + postprocesado) |
| E4 | ajustable (gris estándar/manzana/ponderado/retroproyección, filtro, gamma) | Optuna (preprocesado + modelo + postprocesado) |

Optuna (TPE con semilla fija y poda por la mediana tras cada pliegue)
maximiza el F1 medio de los pliegues; `OPTUNA_INTENTOS` en `config.py` fija el
número de intentos. El primer intento es siempre una configuración de
referencia (`params_iniciales_optuna` del modelo), para que la búsqueda parta
de algo que ya funciona; en E4 se prueba además la mejor configuración de E3,
así que E4 no puede quedar por debajo de E3 en la búsqueda. Todos los modelos
(M1–M7) están en un único notebook,
[`experimentos/modelos.ipynb`](./experimentos/modelos.ipynb), y sus resultados
en `resultados/modelos/`.

Cada búsqueda se guarda en `resultados/modelos/optuna/<modelo>.db` (SQLite, un
estudio por experimento) y se versiona. Al volver a ejecutar el notebook solo
se ejecutan los intentos que falten, así que no se repiten las ≈ 9 horas de
búsqueda de KNN, SVM y Random Forest; con las búsquedas ya guardadas, el
notebook completo tarda alrededor de una hora (E1, E2 y la reevaluación de las
mejores configuraciones). Si cambias el código de un modelo, borra su `.db`
para que se repita su búsqueda, y haz commit solo del `.db` de tu modelo para
no pisar los de los demás.

### Cómo añadir un modelo

1. Crear `src/modelos/mN_nombre.py` con una clase que herede de `ModeloBase`
   (ver `m1_umbralizacion.py` como ejemplo) y defina:
   - `nombre`, `params_por_defecto` (los de E1/E2) y `rangos` (para Optuna).
   - `fit(imagenes, mascaras)` si es supervisado (recibe `ImagenProcesada`
     con `rgb`, `color` y `gris`, y las máscaras a escala 0,5).
   - `score_map(imagen)`: mapa uint8 0–255, mayor = más manzana (para las
     curvas ROC y PR).
   - `mascara_cruda(mapa)`: máscara booleana a partir del mapa de
     puntuación, antes del postprocesado.
   - Opcional: `params_iniciales_optuna` y un `espacio_busqueda` propio si
     algunos parámetros solo tienen sentido con otros (como en M1).
2. Registrarla en `src/modelos/__init__.py` (`MODELOS["mN"] = Clase`).
3. Probarla primero solo con E1 y E2, que son rápidos:

```python
from src.experimentos import ejecutar_modelo
salidas = ejecutar_modelo(MiModelo, muestras, pliegues, n_intentos=0, experimentos=["E1", "E2"])
```

4. Añadirla a `MODELOS_A_EJECUTAR` en el notebook de modelos para E1–E4.

### Modelos supervisados por píxel (M3 y M5–M7)

`src/modelos/por_pixel.py` define `ModeloPorPixel`, la base común de la mezcla
de gaussianas, el KNN, la SVM y el Random Forest. Se encarga de:

- Muestrear los píxeles de entrenamiento: `pixeles_por_clase` de manzana y de
  fondo de cada imagen, para que ni el fondo ni las imágenes con muchas
  manzanas dominen.
- Calcular el vector de características (`src/caracteristicas/vector.py`):
  los 3 canales de `imagen.color` (RGB en P0, Lab en P7), el gris del
  preprocesado, su media local, la desviación local, Sobel y el LBP
  retroproyectado. Se estandarizan con la media y la desviación de train.
- Calibrar el umbral: como se entrena con clases equilibradas pero en la imagen
  solo hay ≈ 4 % de manzana, tras entrenar se elige el umbral con mejor F1 en
  una muestra uniforme de píxeles de train (`calibrar_umbral`, activado por
  defecto). Con un umbral fijo de 0,5 el modelo marca demasiado.
- Opcional, para los modelos lentos: `paso_prediccion = 2` predice uno de cada
  2 píxeles en cada eje e interpola el mapa (≈ 35 % menos tiempo, 0,01–0,04
  menos de F1 con un Random Forest de prueba).

Cada modelo solo implementa `entrenar(x, y)` y `probabilidad(x)` con `cv2.ml`
y añade sus parámetros a una copia de `PARAMS_COMUNES` y `RANGOS_COMUNES`. Están hechos
M5 (`m5_knn.py`, fracción de vecinos que son manzana), M6 (`m6_svm.py`,
sigmoide de la distancia al hiperplano) y M7 (`m7_random_forest.py`, fracción
de árboles que votan manzana). M3 (`m3_gmm.py`) también hereda de
`ModeloPorPixel`: ajusta una mezcla de gaussianas por clase con EM y puntúa con
la razón de verosimilitudes. Una evaluación con validación cruzada tarda ≈ 30 s
con la SVM, ≈ 50 s con el GMM y 2–3 min con el KNN y el Random Forest.

M4 (`m4_meanshift.py`) es, como M2, un modelo por imagen: segmenta cada imagen
con `cv2.pyrMeanShiftFiltering`, puntúa cada región con su gris medio y
umbraliza (umbral calibrado en train, Otsu o fijo). Una evaluación tarda ≈ 40 s.

Nota: `cv2.ml` no está en OpenCV 5, por eso `requirements.txt` fija
`opencv-python<5`. Si tu entorno tiene la 5, reinstala con
`pip install -r requirements.txt`.

## Fase 3: métricas por objeto y test externo

- `src/metricas/deteccion.py`: métricas por manzana. Separa las manzanas de la
  máscara real y de la predicha (componentes conexas; como variante, watershed
  sobre la transformada de distancia), las empareja si su IoU ≥ 0,5 y da la
  precisión, el recall y el F1 de manzanas, el error de conteo (MAE y sesgo),
  el IoU medio de las parejas y la distancia de Hausdorff entre contornos.
  También da el F1 de manzanas con umbrales de IoU de 0,1 a 0,9, porque con
  manzanas de r ≈ 12 px un borde de 2 px ya baja mucho el IoU.
- [`experimentos/metricas_objeto.ipynb`](./experimentos/metricas_objeto.ipynb):
  comprobaciones de las métricas y métricas por objeto de la mejor
  configuración (E4) de cada modelo en validación cruzada. Resultados en
  `resultados/metricas_objeto/`.
- `src/test_externo.py` y [`experimentos/test.ipynb`](./experimentos/test.ipynb):
  evaluación final en `manzanas_test_set/` (30 imágenes). Cada modelo se
  reentrena con las 100 imágenes de desarrollo con su mejor configuración de E4
  (leída del `.db`, sin lanzar búsquedas) y predice el test una sola vez.
  Resultados en `resultados/test/`. No se debe cambiar ningún modelo ni
  hiperparámetro a partir de estos resultados.

- `src/metricas/estadistica.py` y
  [`experimentos/estadistica.ipynb`](./experimentos/estadistica.ipynb): test de
  rangos con signo de Wilcoxon (aproximación normal con corrección de empates y
  de continuidad, en NumPy y `math.erfc`) sobre el F1 de cada imagen, con
  corrección de Holm por comparaciones múltiples. Compara los modelos entre sí
  en validación cruzada y en el test, y E1, E2 y E4 de cada modelo. Resultados
  en `resultados/estadistica/`.

### Orden de ejecución de los resultados

Ejecuta los notebooks desde la raíz del repositorio y con el kernel del entorno
del proyecto. Para generar los resultados finales, sigue este orden:

1. [`experimentos/modelos.ipynb`](./experimentos/modelos.ipynb): genera los
   resultados de E1–E4 y las búsquedas de Optuna. Con las bases de datos ya
   guardadas tarda alrededor de una hora; sin ellas, las búsquedas pueden
   prolongarse muchas horas.
2. [`experimentos/metricas_objeto.ipynb`](./experimentos/metricas_objeto.ipynb):
   calcula las métricas por manzana en validación cruzada. La última ejecución
   registrada tardó unos 23 minutos; el tiempo depende del equipo.
3. [`experimentos/test.ipynb`](./experimentos/test.ipynb): compara el test
   externo con la validación cruzada y tarda alrededor de 5 minutos. Ejecútalo
   para la evaluación final y no uses sus resultados para ajustar los modelos.
4. [`experimentos/estadistica.ipynb`](./experimentos/estadistica.ipynb):
   compara los resultados por imagen y tarda alrededor de 8 minutos.

Los notebooks de EDA y preprocesado se describen en sus secciones anteriores.
Para ejecutar estos cuatro notebooks desde PowerShell:

```powershell
.\.venv-project\Scripts\jupyter-nbconvert.exe --to notebook --execute --inplace experimentos/modelos.ipynb
.\.venv-project\Scripts\jupyter-nbconvert.exe --to notebook --execute --inplace experimentos/metricas_objeto.ipynb
.\.venv-project\Scripts\jupyter-nbconvert.exe --to notebook --execute --inplace experimentos/test.ipynb
.\.venv-project\Scripts\jupyter-nbconvert.exe --to notebook --execute --inplace experimentos/estadistica.ipynb
```

`metricas_objeto.ipynb` genera los resultados por imagen que necesita el análisis
estadístico y el resumen que usa el notebook del test para compararlo con la
validación cruzada. `estadistica.ipynb` necesita, por tanto, los resultados de
los tres pasos anteriores.

## Exploración de las predicciones con FiftyOne

[`experimentos/fiftyone.ipynb`](./experimentos/fiftyone.ipynb) carga las 130
imágenes en [FiftyOne](https://docs.voxel51.com/) con su anotación y el mapa de
errores de cada modelo (aciertos, falsos positivos y manzanas sin detectar),
junto con el F1 de píxel, el F1 de manzanas y el error de conteo de cada imagen,
para revisar las predicciones imagen a imagen y filtrarlas. No forma parte del
sistema de segmentación. FiftyOne instala dependencias que el proyecto no usa
(entre ellas scikit-learn), así que va en un entorno aparte:

```powershell
py -3.12 -m venv .venv-fiftyone
.\.venv-fiftyone\Scripts\python.exe -m pip install -r requirements-fiftyone.txt
.\.venv-fiftyone\Scripts\python.exe -m ipykernel install --sys-prefix --name fiftyone-manzanas --display-name "Python (fiftyone-manzanas)"
```

Necesita los resultados de `estadistica.ipynb`, `metricas_objeto.ipynb` y
`test.ipynb`. La primera ejecución tarda ≈20 min, porque reentrena cada modelo en
los pliegues y en desarrollo completo; los mapas se guardan en
`.cache/fiftyone/` y las siguientes ejecuciones tardan segundos.