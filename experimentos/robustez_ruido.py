"""Robustez de los filtros ante ruido sintético (ESQUEMA_PROYECTO.md, §3.1).

Las imágenes reales casi no tienen ruido sal y pimienta (EDA §9), así que para
demostrar para qué sirve cada filtro se añade ruido artificial a las imágenes
de validación y se mide cuánto F1 recupera cada uno.

Cadena fija para aislar el efecto del filtro:
    ruido → filtro → gris de manzana (Cr + 255 − Cb)/2 → M1 (umbral fijo) → postprocesado

El umbral fijo se calibra UNA vez en train sin ruido (máximo F1 global del gris
de manzana) y no se toca después: así las diferencias se deben solo al ruido y
al filtro. Con Otsu el umbral se movería con el ruido y mezclaría los dos efectos.

Salida: resultados/tablas/robustez_ruido.csv y .md

Uso:
    python experimentos/robustez_ruido.py
"""

from __future__ import annotations

import comun  # noqa: F401

import numpy as np  # noqa: E402

from comun import TABLAS_DIR, cargar_splits  # noqa: E402
from config import RANDOM_SEED  # noqa: E402
from src.evaluacion import Muestra, evaluar  # noqa: E402
from src.metricas.curvas import curves_from_histograms, score_histograms  # noqa: E402
from src.preprocesado.color import gray_cr_minus_cb  # noqa: E402
from src.modelos.m1_umbralizacion import Umbralizacion  # noqa: E402
from src.preprocesado.pipelines import FILTROS_ROBUSTEZ, Pipeline  # noqa: E402
from src.preprocesado.ruido import add_gaussian_noise, add_salt_and_pepper  # noqa: E402
from src.visualizacion.tablas import guardar_csv, guardar_markdown, tabla_markdown  # noqa: E402

RUIDOS = {
    "sin ruido": None,
    "sal y pimienta 2 %": ("sp", 0.02),
    "sal y pimienta 5 %": ("sp", 0.05),
    "gaussiano σ=15": ("gauss", 15.0),
    "gaussiano σ=30": ("gauss", 30.0),
}


def con_ruido(muestras: list[Muestra], ruido, semilla: int) -> list[Muestra]:
    if ruido is None:
        return muestras
    rng = np.random.default_rng(semilla)
    tipo, nivel = ruido
    salida = []
    for m in muestras:
        imagen = add_salt_and_pepper(m.imagen, nivel, rng) if tipo == "sp" else add_gaussian_noise(m.imagen, nivel, rng)
        salida.append(Muestra(m.image_id, m.variedad, imagen, m.mascara, m.mascara_original))
    return salida


def main() -> None:
    datos = cargar_splits()
    validacion = datos["validation"]
    pos = neg = 0
    for m in datos["train"]:
        p, n = score_histograms(gray_cr_minus_cb(m.imagen), m.mascara)
        pos, neg = pos + p, neg + n
    umbral = curves_from_histograms(pos, neg)["best_f1_threshold"]
    print(f"Umbral calibrado en train: {umbral}")
    modelo = Umbralizacion({"metodo": "fijo", "umbral_fijo": umbral - 1})
    filas = []
    for nombre_ruido, ruido in RUIDOS.items():
        ruidosas = con_ruido(validacion, ruido, RANDOM_SEED)
        fila = {"ruido": nombre_ruido}
        for nombre_filtro, pasos in FILTROS_ROBUSTEZ.items():
            pipeline = Pipeline(f"rob_{nombre_filtro}", nombre_filtro, list(pasos), gris="manzana")
            resultado = evaluar(pipeline, modelo, ruidosas, con_curvas=False)
            fila[nombre_filtro] = resultado.resumen["f1"]
            fila[f"{nombre_filtro}_std"] = resultado.resumen["f1_std"]
        filas.append(fila)
        print(nombre_ruido.ljust(20), "  ".join(f"{f}={fila[f]:.3f}" for f in FILTROS_ROBUSTEZ))

    guardar_csv(filas, TABLAS_DIR / "robustez_ruido.csv")
    texto = (
        "# Robustez al ruido sintético (validación)\n\n"
        "F1 por imagen (media ± desviación) de la cadena filtro → gris de manzana → "
        f"umbral fijo {umbral} (calibrado en train) → postprocesado, con cada filtro en "
        "sus parámetros por defecto.\n\n"
        + tabla_markdown(filas, ["ruido", *FILTROS_ROBUSTEZ])
    )
    guardar_markdown(texto, TABLAS_DIR / "robustez_ruido.md")
    print(f"\nTabla en {TABLAS_DIR / 'robustez_ruido.md'}")


if __name__ == "__main__":
    main()
