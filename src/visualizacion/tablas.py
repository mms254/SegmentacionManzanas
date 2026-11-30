"""Guardado de tablas de resultados en CSV y Markdown (sin pandas)."""

from __future__ import annotations

import csv
from pathlib import Path
from typing import Sequence


def _formato(valor) -> str:
    if isinstance(valor, float):
        return f"{valor:.4f}"
    return str(valor)


def guardar_csv(filas: Sequence[dict], ruta: Path) -> None:
    ruta.parent.mkdir(parents=True, exist_ok=True)
    columnas: list[str] = []
    for fila in filas:
        columnas.extend(c for c in fila if c not in columnas)
    with ruta.open("w", newline="", encoding="utf-8") as fichero:
        escritor = csv.DictWriter(fichero, fieldnames=columnas)
        escritor.writeheader()
        escritor.writerows(filas)


def tabla_markdown(filas: Sequence[dict], columnas: Sequence[str], con_std: bool = True) -> str:
    """Tabla Markdown; si existe `<col>_std`, muestra «media ± std»."""
    lineas = ["| " + " | ".join(columnas) + " |", "|" + "---|" * len(columnas)]
    for fila in filas:
        celdas = []
        for columna in columnas:
            valor = fila.get(columna, "")
            std = fila.get(f"{columna}_std")
            if con_std and isinstance(valor, float) and std is not None:
                celdas.append(f"{valor:.3f} ± {std:.3f}")
            else:
                celdas.append(_formato(valor) if not isinstance(valor, float) else f"{valor:.3f}")
        lineas.append("| " + " | ".join(celdas) + " |")
    return "\n".join(lineas) + "\n"


def guardar_markdown(texto: str, ruta: Path) -> None:
    ruta.parent.mkdir(parents=True, exist_ok=True)
    ruta.write_text(texto, encoding="utf-8")
