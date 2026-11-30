# Segmentación clásica de manzanas

Proyecto de Visión por Computador I para segmentar manzanas en imágenes de campo
con técnicas tradicionales de procesamiento de imagen y aprendizaje clásico.
El diseño y las fases del trabajo están descritos en
[ESQUEMA_PROYECTO.md](./ESQUEMA_PROYECTO.md).

## Fase 0: datos, métricas y EDA

El loader de `src/datos/loader.py` empareja imágenes y máscaras por nombre,
convierte las imágenes BGR de OpenCV a RGB, binariza las máscaras con el umbral
`>127`, valida las dimensiones y guarda una caché local `.npy` en `.cache/`.
El test lo forman imágenes nuevas que se entregan aparte, así que las 100
imágenes son el conjunto de desarrollo y se usa **validación cruzada de 5
pliegues** (`stratified_kfold`, `N_FOLDS = 5` en `config.py`): 5 pliegues de 20
imágenes, por imagen, estratificados por variedad y con semilla fija. Cada
imagen se valida una sola vez y cada pliegue tiene 13–14 amarillas y 6–7 rojas.
`img_000`–`img_065` son amarillas (66) y `img_066`–`img_099` rojas (34),
comprobado midiendo el color de las máscaras.

- `src/metricas/pixel.py`: F1/Dice, IoU, MCC, balanced accuracy, kappa de Cohen
  y tasas de confusión, en NumPy y sin scikit-learn.
- `src/metricas/curvas.py`: ROC, Precision-Recall, ROC-AUC y Average Precision
  exactas a partir de histogramas de puntuación (mapas uint8).
- `src/metricas/objeto.py`: componentes conexas con área, radio, circularidad y
  solidez normalizadas respecto a un disco digital (métricas por manzana).
- `src/preprocesado/color.py`: canales de color, distancia circular del matiz al
  rojo, candidatos a "gris de manzana" y retroproyección del histograma 2D.
  Las reutilizará el preprocesado (P5/P6).
- `src/caracteristicas/textura.py`: desviación local, Sobel, Laplaciana de la
  Gaussiana, LBP, contraste LBP y retroproyección de códigos LBP (características
  para los modelos supervisados).
- `src/preprocesado/ruido.py`: estimación de ruido (Immerkær, sal y pimienta) y
  simulación de ruido para el experimento de robustez.

## Entorno, EDA y pruebas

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

El dataset debe estar en `dataset_manzanas/`, con las subcarpetas `imagenes/`
y `mascaras/`.

Para cargar el dataset y recorrer los pliegues desde Python:

```python
from src.datos.loader import load_dataset, stratified_kfold

samples = load_dataset()
for fold in stratified_kfold(samples):
    print(len(fold.train), len(fold.validation))   # 80 20
```

## Fase 1: preprocesado, postprocesado y primer modelo

- `src/preprocesado/filtros.py`: media, gaussiano, mediana, bilateral y Kalman
  (tema 9) aplicado por filas y columnas.
- `src/preprocesado/contraste.py`: gamma, transformada logarítmica,
  ecualización y CLAHE, siempre sobre la luminosidad para no alterar el color.
- `src/preprocesado/pipelines.py`: configuraciones P0–P6 (y PK, con Kalman).
  Cada una entrega `rgb`, `color` (RGB o Lab) y `gris` (gris estándar en
  P0–P4, gris de manzana en P5, retroproyección Cr–Cb aprendida en P6). Los
  parámetros se llaman `paso__parametro` y `espacio_busqueda(trial)` da sus
  rangos para Optuna (E4).
- `src/preprocesado/postprocesado.py`: apertura, cierre, filtro de componentes
  por área y circularidad, y watershed para separar manzanas.
- `src/modelos/base.py`: interfaz común (`fit`, `score_map`, `mascara_cruda`,
  `predict`, `espacio_busqueda`). `src/modelos/m1_umbralizacion.py`: Otsu,
  iterativo, multi-Otsu, adaptativo, Niblack y Sauvola.
- `src/evaluacion.py`: trabaja a escala 0,5 y evalúa a resolución original;
  métricas por imagen, micro, ROC-AUC/PR-AUC y desglose por variedad.

Experimentos (sobre validación; el test se reserva para el final):

```powershell
python experimentos/ablacion_preprocesado.py --modelo m1
python experimentos/robustez_ruido.py
```

Guardan las tablas en `resultados/tablas/` (CSV y Markdown) y las figuras en
`resultados/figuras/`. La fila P0 de la ablación es el experimento E1 del
modelo y la mejor configuración es la que se usa en E2.
