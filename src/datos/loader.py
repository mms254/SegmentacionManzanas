from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from config import (
    CACHE_DIR,
    DATASET_DIR,
    N_FOLDS,
    RANDOM_SEED,
    YELLOW_IMAGE_MAX_INDEX,
)

_IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}
_IMAGE_ID_PATTERN = re.compile(r"(\d+)$")


def _decode_image(path: Path, read_flags: int) -> np.ndarray:
    encoded = np.fromfile(path, dtype=np.uint8)
    decoded = cv2.imdecode(encoded, read_flags)
    if decoded is None:
        raise ValueError(f"No se pudo leer el archivo de imagen: {path}")
    return decoded


@dataclass(frozen=True)
class DatasetSample:
    image_id: str
    image: np.ndarray
    mask: np.ndarray
    variety: str


@dataclass(frozen=True)
class DatasetFold:
    """Un pliegue de la validación cruzada: imágenes de entrenamiento y de validación."""

    train: tuple[str, ...]
    validation: tuple[str, ...]


def _read_or_cache(
    source_path: Path,
    cache_path: Path,
    read_flags: int,
    convert_image_to_rgb: bool = False,
) -> np.ndarray:
    if cache_path.is_file() and cache_path.stat().st_mtime_ns >= source_path.stat().st_mtime_ns:
        cached = np.load(cache_path, allow_pickle=False)
        if cached.ndim == (3 if convert_image_to_rgb else 2):
            return cached

    decoded = _decode_image(source_path, read_flags)
    if convert_image_to_rgb:
        decoded = cv2.cvtColor(decoded, cv2.COLOR_BGR2RGB)

    cache_path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = cache_path.with_name(f"{cache_path.stem}.tmp.npy")
    with temporary_path.open("wb") as cache_file:
        np.save(cache_file, decoded, allow_pickle=False)
    temporary_path.replace(cache_path)
    return decoded


def _variety_for(image_id: str) -> str:
    match = _IMAGE_ID_PATTERN.search(image_id)
    if match is None:
        raise ValueError(
            f"El identificador '{image_id}' no termina en un índice numérico; "
            "no se puede determinar la variedad a partir del orden del dataset."
        )
    index = int(match.group(1))
    return "amarilla" if index <= YELLOW_IMAGE_MAX_INDEX else "roja"


def load_dataset(
    dataset_dir: Path = DATASET_DIR,
    cache_dir: Path = CACHE_DIR,
    use_cache: bool = True,
) -> list[DatasetSample]:
    """Carga pares imagen-máscara; entrega imágenes RGB y máscaras booleanas."""
    dataset_dir = Path(dataset_dir)
    images_dir = dataset_dir / "imagenes"
    masks_dir = dataset_dir / "mascaras"
    if not images_dir.is_dir() or not masks_dir.is_dir():
        raise FileNotFoundError(
            f"Se esperaban las carpetas 'imagenes' y 'mascaras' en: {dataset_dir}"
        )

    image_paths = sorted(
        path
        for path in images_dir.iterdir()
        if path.is_file() and path.suffix.lower() in _IMAGE_EXTENSIONS
    )
    mask_paths = {
        path.stem: path
        for path in masks_dir.iterdir()
        if path.is_file() and path.suffix.lower() in _IMAGE_EXTENSIONS
    }
    image_stems = [path.stem for path in image_paths]
    if not image_paths:
        raise ValueError(f"No se encontraron imágenes en: {images_dir}")
    if len(set(image_stems)) != len(image_stems):
        raise ValueError(f"Hay identificadores de imagen duplicados en: {images_dir}")

    missing_masks = sorted(set(image_stems) - set(mask_paths))
    orphan_masks = sorted(set(mask_paths) - set(image_stems))
    if missing_masks or orphan_masks:
        raise ValueError(
            f"Los pares imagen-máscara no coinciden. "
            f"Sin máscara: {missing_masks}; sin imagen: {orphan_masks}"
        )

    samples: list[DatasetSample] = []
    expected_shape: tuple[int, int] | None = None
    for image_path in image_paths:
        mask_path = mask_paths[image_path.stem]
        if use_cache:
            image_cache_path = cache_dir / "imagenes" / f"{image_path.stem}.npy"
            mask_cache_path = cache_dir / "mascaras" / f"{mask_path.stem}.npy"
            image = _read_or_cache(image_path, image_cache_path, cv2.IMREAD_COLOR, True)
            raw_mask = _read_or_cache(mask_path, mask_cache_path, cv2.IMREAD_GRAYSCALE)
        else:
            image_bgr = _decode_image(image_path, cv2.IMREAD_COLOR)
            raw_mask = _decode_image(mask_path, cv2.IMREAD_GRAYSCALE)
            image = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)

        if image.shape[:2] != raw_mask.shape:
            raise ValueError(
                f"Dimensiones incompatibles para '{image_path.stem}': "
                f"imagen {image.shape[:2]}, máscara {raw_mask.shape}"
            )
        if expected_shape is None:
            expected_shape = image.shape[:2]
        elif image.shape[:2] != expected_shape:
            raise ValueError(
                f"Resolución inconsistente en '{image_path.stem}': "
                f"esperada {expected_shape}, obtenida {image.shape[:2]}"
            )

        samples.append(
            DatasetSample(
                image_id=image_path.stem,
                image=image,
                mask=raw_mask > 127,
                variety=_variety_for(image_path.stem),
            )
        )
    return samples


def stratified_kfold(
    samples: list[DatasetSample],
    n_folds: int = N_FOLDS,
    seed: int = RANDOM_SEED,
) -> list[DatasetFold]:
    """Validación cruzada de k pliegues, por imagen y estratificada por variedad.

    Las 100 imágenes son el conjunto de desarrollo: el test lo da el profesor
    aparte. Cada imagen aparece exactamente una vez en validación. Dentro de cada
    variedad las imágenes se barajan (semilla fija) y se reparten en orden entre
    los pliegues; la variedad siguiente empieza en el pliegue donde terminó la
    anterior, así los pliegues quedan del mismo tamaño (66 + 34 → 5 × 20, con
    13–14 amarillas y 6–7 rojas en cada uno).
    """
    if n_folds < 2:
        raise ValueError("Se necesitan al menos 2 pliegues.")
    if len(samples) < n_folds:
        raise ValueError(f"No hay imágenes suficientes ({len(samples)}) para {n_folds} pliegues.")

    groups: dict[str, list[str]] = {}
    for sample in samples:
        groups.setdefault(sample.variety, []).append(sample.image_id)

    rng = np.random.default_rng(seed)
    validation_ids: list[list[str]] = [[] for _ in range(n_folds)]
    next_fold = 0
    for variety in sorted(groups):
        shuffled_ids = rng.permutation(np.asarray(sorted(groups[variety])))
        for image_id in shuffled_ids.tolist():
            validation_ids[next_fold].append(image_id)
            next_fold = (next_fold + 1) % n_folds

    all_ids = sorted(sample.image_id for sample in samples)
    folds: list[DatasetFold] = []
    for fold_validation in validation_ids:
        held_out = set(fold_validation)
        folds.append(
            DatasetFold(
                train=tuple(image_id for image_id in all_ids if image_id not in held_out),
                validation=tuple(sorted(fold_validation)),
            )
        )
    return folds
