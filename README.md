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

Ejecuta las pruebas con:

```powershell
python -m unittest discover -s tests
```

El dataset debe estar en `dataset_manzanas/`, con las subcarpetas `imagenes/`
y `mascaras/`.

Para cargar el dataset y recorrer los pliegues desde Python:

```python
from src.datos.loader import load_dataset, stratified_kfold

samples = load_dataset()
for fold in stratified_kfold(samples):
    print(len(fold.train), len(fold.validation))   # 80 20
```
