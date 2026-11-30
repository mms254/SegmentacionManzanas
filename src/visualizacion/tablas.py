"""Guardado de tablas de resultados en CSV y Markdown (sin pandas)."""

from __future__ import annotations

import csv
from pathlib import Path


def guardar_csv(filas: list, ruta: Path) -> None:
    """Guarda una lista de diccionarios; las columnas son la unión de sus claves."""
    ruta.parent.mkdir(parents=True, exist_ok=True)
    columnas = []
    for fila in filas:
        for columna in fila:
            if columna not in columnas:
                columnas.append(columna)
    with ruta.open("w", newline="", encoding="utf-8") as fichero:
        escritor = csv.DictWriter(fichero, fieldnames=columnas)
        escritor.writeheader()
        escritor.writerows(filas)


def formatear(fila: dict, columna: str) -> str:
    """Texto de una celda: «media ± desviación» si existe `<columna>_std`."""
    valor = fila.get(columna, "")
    if not isinstance(valor, float):
        return str(valor)
    desviacion = fila.get(columna + "_std")
    if desviacion is None:
        return f"{valor:.3f}"
    return f"{valor:.3f} ± {desviacion:.3f}"


def tabla_markdown(filas: list, columnas: list) -> str:
    """Tabla en Markdown para la memoria."""
    lineas = ["| " + " | ".join(columnas) + " |", "|" + "---|" * len(columnas)]
    for fila in filas:
        celdas = []
        for columna in columnas:
            celdas.append(formatear(fila, columna))
        lineas.append("| " + " | ".join(celdas) + " |")
    return "\n".join(lineas) + "\n"


def guardar_markdown(texto: str, ruta: Path) -> None:
    ruta.parent.mkdir(parents=True, exist_ok=True)
    ruta.write_text(texto, encoding="utf-8")
