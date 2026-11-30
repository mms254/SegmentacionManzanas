"""Ablación del preprocesado (ESQUEMA_PROYECTO.md, §6.1).

Evalúa un modelo con hiperparámetros por defecto sobre cada configuración de
preprocesado (P0 … P6, más PK con Kalman) y guarda:

- resultados/tablas/ablacion_<modelo>_<split>.csv  (resumen por configuración)
- resultados/tablas/ablacion_<modelo>_<split>_por_imagen.csv
- resultados/tablas/ablacion_<modelo>_<split>.md   (tabla para la memoria)
- resultados/figuras/ablacion_<modelo>_<split>_ejemplos.png
- resultados/figuras/ablacion_<modelo>_<split>_pr.png  (curvas PR)

La fila P0 es el experimento E1 del modelo (sin preprocesado, parámetros por
defecto) y la mejor configuración es la que se usará en E2.

Uso:
    python experimentos/ablacion_preprocesado.py --modelo m1
    python experimentos/ablacion_preprocesado.py --modelo m1 --configs P0 P5 P6
"""

from __future__ import annotations

import argparse
import time

import comun  # noqa: F401  (añade la raíz del proyecto a sys.path)

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from comun import FIGURAS_DIR, TABLAS_DIR, cargar_splits, superposicion  # noqa: E402
from src.evaluacion import ajustar, evaluar  # noqa: E402
from src.modelos import MODELOS  # noqa: E402
from src.preprocesado.pipelines import configuraciones  # noqa: E402
from src.visualizacion.tablas import guardar_csv, guardar_markdown, tabla_markdown  # noqa: E402

COLUMNAS_TABLA = ["config", "descripcion", "f1", "iou", "mcc", "precision", "recall",
                  "pr_auc", "roc_auc", "f1_amarilla", "f1_roja", "tiempo_medio_s"]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--modelo", default="m1", choices=sorted(MODELOS))
    parser.add_argument("--split", default="validation", choices=["validation", "test"])
    parser.add_argument("--configs", nargs="*", default=None, help="Subconjunto de configuraciones")
    args = parser.parse_args()
    if args.split == "test":
        print("AVISO: evaluando en TEST. Hazlo solo una vez, con todo ya decidido en validación.")

    datos = cargar_splits()
    evaluadas = datos[args.split]
    todas = configuraciones()
    ids = args.configs or list(todas)

    resumenes, por_imagen, curvas, ejemplos = [], [], {}, {}
    muestras_ejemplo = [next(m for m in evaluadas if m.variedad == v) for v in ("amarilla", "roja")]

    for config_id in ids:
        pipeline = todas[config_id]
        modelo = MODELOS[args.modelo]()
        inicio = time.perf_counter()
        ajustar(pipeline, modelo, datos["train"])
        resultado = evaluar(pipeline, modelo, evaluadas)
        resumen = {"config": config_id, "descripcion": pipeline.descripcion, **resultado.resumen}
        resumenes.append(resumen)
        por_imagen.extend({"config": config_id, **fila} for fila in resultado.filas)
        curvas[config_id] = resultado.curvas
        ejemplos[config_id] = []
        for m in muestras_ejemplo:
            procesada = pipeline.aplicar(m.imagen)
            ejemplos[config_id].append((procesada.gris, superposicion(m.imagen, m.mascara, modelo.predict(procesada))))
        print(f"{config_id:3s}  F1={resumen['f1']:.3f}±{resumen['f1_std']:.3f}  IoU={resumen['iou']:.3f}  "
              f"MCC={resumen['mcc']:.3f}  PR-AUC={resumen['pr_auc']:.3f}  "
              f"F1 amarilla={resumen['f1_amarilla']:.3f}  roja={resumen['f1_roja']:.3f}  "
              f"({time.perf_counter() - inicio:.1f} s)")

    base = f"ablacion_{args.modelo}_{args.split}"
    guardar_csv(resumenes, TABLAS_DIR / f"{base}.csv")
    guardar_csv(por_imagen, TABLAS_DIR / f"{base}_por_imagen.csv")
    mejor = max(resumenes, key=lambda r: r["f1"])
    texto = (
        f"# Ablación del preprocesado: {args.modelo}, split {args.split}\n\n"
        "Hiperparámetros por defecto. Métricas por imagen (media ± desviación), "
        "PR-AUC y ROC-AUC globales sobre el mapa de puntuación.\n\n"
        + tabla_markdown(resumenes, COLUMNAS_TABLA)
        + f"\nMejor configuración por F1: **{mejor['config']}** ({mejor['descripcion']}).\n"
    )
    guardar_markdown(texto, TABLAS_DIR / f"{base}.md")

    # Figura de ejemplos: gris y predicción para una imagen de cada variedad.
    fig, ejes = plt.subplots(len(ids), 4, figsize=(10, 3.2 * len(ids)))
    ejes = np.atleast_2d(ejes)
    titulos = ["gris (amarilla)", "predicción (amarilla)", "gris (roja)", "predicción (roja)"]
    for fila, config_id in enumerate(ids):
        for col, (gris, sup) in enumerate(ejemplos[config_id]):
            ejes[fila, 2 * col].imshow(gris, cmap="gray", vmin=0, vmax=255)
            ejes[fila, 2 * col + 1].imshow(sup)
        for col in range(4):
            ejes[fila, col].set_xticks([])
            ejes[fila, col].set_yticks([])
            if fila == 0:
                ejes[fila, col].set_title(titulos[col], fontsize=9)
        ejes[fila, 0].set_ylabel(config_id, fontsize=11)
    fig.suptitle("Verde: acierto · Rojo: falso positivo · Azul: falso negativo", fontsize=10)
    fig.tight_layout(rect=(0, 0, 1, 0.985))
    FIGURAS_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIGURAS_DIR / f"{base}_ejemplos.png", dpi=90)
    plt.close(fig)

    fig, eje = plt.subplots(figsize=(6, 5))
    for config_id in ids:
        c = curvas[config_id]
        eje.plot(c["recall"], c["precision"], label=f"{config_id} (AP={c['average_precision']:.2f})")
    eje.set_xlabel("Recall")
    eje.set_ylabel("Precisión")
    eje.set_title(f"Curvas PR del mapa de puntuación ({args.modelo}, {args.split})")
    eje.legend(fontsize=8)
    eje.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(FIGURAS_DIR / f"{base}_pr.png", dpi=110)
    plt.close(fig)
    print(f"\nTablas en {TABLAS_DIR} · figuras en {FIGURAS_DIR}")


if __name__ == "__main__":
    main()
