"""Configuración global: rutas del proyecto y parámetros compartidos por el pipeline."""

from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parent
DATASET_DIR = PROJECT_ROOT / "dataset_manzanas"
CACHE_DIR = PROJECT_ROOT / ".cache" / "dataset_manzanas"

RANDOM_SEED = 42
# Las 100 imágenes son el conjunto de desarrollo; se da un test aparte
# con imágenes nuevas. Se usa validación cruzada de 5 pliegues (80/20).
N_FOLDS = 5
# img_000–img_065: huerto de manzanas amarillo-verdosas; img_066–img_099: manzanas
# rojas. Verificado midiendo el color (a* de Lab) de los píxeles de manzana de cada
# máscara y revisando las imágenes a mano (66 amarillas / 34 rojas).
YELLOW_IMAGE_MAX_INDEX = 65
IMAGE_SCALE = 0.5
EDA_OUTPUT_DIR = PROJECT_ROOT / "resultados" / "eda"
PREPROCESADO_OUTPUT_DIR = PROJECT_ROOT / "resultados" / "preprocesado"
MODELOS_OUTPUT_DIR = PROJECT_ROOT / "resultados" / "modelos"
# Intentos de Optuna por modelo y experimento (E3 y E4)
OPTUNA_INTENTOS = 40
# Búsquedas de Optuna guardadas (una base SQLite por modelo): al volver a ejecutar se reanudan
OPTUNA_DIR = MODELOS_OUTPUT_DIR / "optuna"
