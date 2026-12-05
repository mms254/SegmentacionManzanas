"""Evaluación final, de una sola pasada, sobre manzanas_test_set/."""

from __future__ import annotations

import csv
import json
import sys
from pathlib import Path
from operator import itemgetter

import cv2
import numpy as np
import optuna

RAIZ = Path(__file__).resolve().parents[2]
if str(RAIZ) not in sys.path:
    sys.path.insert(0, str(RAIZ))

from config import CACHE_DIR, MODELOS_OUTPUT_DIR, PROJECT_ROOT
from src.datos.loader import cargar_dataset
from src.evaluacion import preparar_muestras, predecir
from src.experimentos import almacen_optuna, describir_preprocesado, entrenar_final, reconstruir
from src.metricas.deteccion import fila_de_imagen, resumir_objetos
from src.metricas.pixel import metricas_de_confusion, metricas_pixel, sumar_conteos
from src.modelos import MODELOS
from src.visualizacion.tablas import guardar_csv, guardar_markdown, tabla_markdown

CARPETA_TEST = PROJECT_ROOT / "manzanas_test_set"
CARPETA_RESULTADOS = PROJECT_ROOT / "resultados" / "test"
MODELOS_A_EJECUTAR = ("m1", "m2", "m3", "m4", "m5", "m6", "m7")
VARIEDADES = ("amarilla", "roja")


def mediana_a_manzana(dato):
    """Mediana del canal a* de Lab en los píxeles de manzana anotados."""
    lab = cv2.cvtColor(dato.imagen, cv2.COLOR_RGB2LAB)
    valores = lab[:, :, 1][dato.mascara]
    if valores.size == 0:
        raise ValueError(f"La máscara de {dato.id_imagen} no contiene manzanas.")
    return float(np.median(valores))


def umbral_variedad(datos_desarrollo):
    """Punto medio entre los extremos de a* de las variedades de desarrollo."""
    medianas = {"amarilla": [], "roja": []}
    for dato in datos_desarrollo:
        if dato.variedad not in medianas:
            raise ValueError(f"Variedad desconocida en desarrollo: {dato.variedad}")
        medianas[dato.variedad].append(mediana_a_manzana(dato))
    for variedad in VARIEDADES:
        if len(medianas[variedad]) == 0:
            raise ValueError(f"No hay imágenes de la variedad {variedad} en desarrollo.")

    maximo_amarilla = max(medianas["amarilla"])
    minimo_roja = min(medianas["roja"])
    if maximo_amarilla >= minimo_roja:
        raise ValueError(
            "Las medianas a* de las variedades de desarrollo se solapan; "
            "no se puede fijar una frontera de clasificación automática."
        )
    frontera = (maximo_amarilla + minimo_roja) / 2.0
    return frontera, medianas


def validar_archivos_test():
    """Exige 30 parejas imagen-máscara PNG con los mismos identificadores."""
    carpeta_imagenes = CARPETA_TEST / "imagenes"
    carpeta_mascaras = CARPETA_TEST / "mascaras"
    if not carpeta_imagenes.is_dir() or not carpeta_mascaras.is_dir():
        raise FileNotFoundError(
            f"Se esperaban las carpetas imagenes/ y mascaras/ en {CARPETA_TEST}"
        )

    ids_imagenes = set()
    for ruta in carpeta_imagenes.glob("*.png"):
        ids_imagenes.add(ruta.stem)
    ids_mascaras = set()
    for ruta in carpeta_mascaras.glob("*.png"):
        ids_mascaras.add(ruta.stem)
    if len(ids_imagenes) != 30 or ids_imagenes != ids_mascaras:
        raise ValueError(
            "El test externo debe contener exactamente 30 imágenes PNG y una "
            "máscara con el mismo identificador por imagen "
            f"(imágenes={len(ids_imagenes)}, máscaras={len(ids_mascaras)})."
        )


def cargar_test(datos_desarrollo):
    """Carga el test y asigna variedad solo para desglosar métricas."""
    validar_archivos_test()
    frontera, medianas_desarrollo = umbral_variedad(datos_desarrollo)
    cache_test = CACHE_DIR.parent / "manzanas_test_set"
    datos_test = cargar_dataset(CARPETA_TEST, cache_test)
    if len(datos_test) != 30:
        raise ValueError(f"Se esperaban 30 imágenes de test, se cargaron {len(datos_test)}.")

    filas_variedad = []
    for dato in datos_test:
        valor_a = mediana_a_manzana(dato)
        dato.variedad = "amarilla" if valor_a < frontera else "roja"
        filas_variedad.append(
            {
                "id_imagen": dato.id_imagen,
                "variedad": dato.variedad,
                "mediana_a_lab": valor_a,
                "frontera_a_lab": frontera,
            }
        )
    return datos_test, filas_variedad, frontera, medianas_desarrollo


def resumir_por_variedad(filas_imagen):
    """Calcula métricas agrupadas por variedad sin usarla para predecir."""
    filas = []
    for variedad in VARIEDADES:
        subconjunto = []
        for fila in filas_imagen:
            if fila["variedad"] == variedad:
                subconjunto.append(fila)
        if len(subconjunto) == 0:
            continue

        confusion = sumar_conteos(subconjunto)
        metricas_pixel = metricas_de_confusion(confusion)
        metricas_objeto = resumir_objetos(subconjunto)
        tiempos = []
        for fila in subconjunto:
            tiempos.append(fila["tiempo_inferencia_s"])
        fila_resumen = {
            "variedad": variedad,
            "n_imagenes": len(subconjunto),
            "tiempo_medio_s": float(np.mean(tiempos)),
        }
        fila_resumen.update(metricas_pixel)
        for clave, valor in metricas_objeto.items():
            if clave not in ("tp_obj", "fp_obj", "fn_obj", "f1_pixel"):
                fila_resumen[clave] = valor
        filas.append(fila_resumen)
    return filas


def ejecutar_test():
    """Carga E4 de SQLite, reentrena en desarrollo y predice el test una vez."""
    datos_desarrollo = cargar_dataset()
    if len(datos_desarrollo) != 100:
        raise ValueError(
            f"Se esperaban 100 imágenes de desarrollo, se cargaron {len(datos_desarrollo)}."
        )

    ids_desarrollo = set()
    for dato in datos_desarrollo:
        ids_desarrollo.add(dato.id_imagen)

    datos_test, filas_variedad, frontera, medianas_desarrollo = cargar_test(datos_desarrollo)
    for dato in datos_test:
        if dato.id_imagen in ids_desarrollo:
            raise ValueError(f"El identificador {dato.id_imagen} aparece en desarrollo y test.")

    muestras_desarrollo = preparar_muestras(datos_desarrollo)
    muestras_test = preparar_muestras(datos_test)
    CARPETA_RESULTADOS.mkdir(parents=True, exist_ok=True)
    guardar_csv(filas_variedad, CARPETA_RESULTADOS / "variedades_test.csv")

    filas_imagen = []
    filas_resumen = []
    filas_variedad = []
    filas_parametros = []

    for nombre_modelo in MODELOS_A_EJECUTAR:
        clase = MODELOS[nombre_modelo]
        estudio = optuna.load_study(
            study_name="E4",
            storage=almacen_optuna(clase),
        )
        parametros = dict(estudio.best_params)
        pipeline, modelo = reconstruir(clase, "E4", parametros)

        # Solo las 100 imágenes de desarrollo llegan al entrenamiento final.
        entrenar_final(pipeline, modelo, muestras_desarrollo)

        filas_modelo = []
        for id_imagen in sorted(muestras_test):
            muestra = muestras_test[id_imagen]
            prediccion, puntuacion, segundos = predecir(pipeline, modelo, muestra)
            fila = {
                "modelo": clase.nombre,
                "id_imagen": id_imagen,
                "variedad": muestra.variedad,
                "tiempo_inferencia_s": segundos,
                "puntuacion_media": float(np.mean(puntuacion)),
            }
            fila.update(metricas_pixel(muestra.mascara_original, prediccion))
            fila.update(fila_de_imagen(muestra.mascara_original, prediccion))
            filas_modelo.append(fila)
            filas_imagen.append(fila)

        confusion = sumar_conteos(filas_modelo)
        resumen_pixel = metricas_de_confusion(confusion)
        resumen_objeto = resumir_objetos(filas_modelo)
        tiempos = []
        for fila in filas_modelo:
            tiempos.append(fila["tiempo_inferencia_s"])
        fila_resumen = {
            "modelo": clase.nombre,
            "experimento": "E4",
            "preprocesado": describir_preprocesado(pipeline),
            "f1_cv_e4": None,
            "f1_test": resumen_pixel["f1"],
            "diferencia_f1_test_cv": None,
            "tiempo_medio_s": float(np.mean(tiempos)),
            "n_imagenes_test": len(filas_modelo),
            "mejor_f1_optuna_cv": float(estudio.best_value),
        }
        fila_resumen.update(resumen_pixel)
        for clave, valor in resumen_objeto.items():
            if clave not in ("tp_obj", "fp_obj", "fn_obj", "f1_pixel"):
                fila_resumen[clave] = valor
        filas_resumen.append(fila_resumen)

        for fila_variedad in resumir_por_variedad(filas_modelo):
            fila_variedad["modelo"] = clase.nombre
            filas_variedad.append(fila_variedad)

        filas_parametros.append(
            {
                "modelo": clase.nombre,
                "f1_optuna_cv": float(estudio.best_value),
                "parametros_e4": json.dumps(parametros, ensure_ascii=False, sort_keys=True),
            }
        )
        print(
            f"{clase.nombre:<20} F1 píxel={resumen_pixel['f1']:.3f} · "
            f"F1 manzana={resumen_objeto['f1_obj']:.3f} · "
            f"MAE conteo={resumen_objeto['mae_conteo']:.2f} · "
            f"{fila_resumen['tiempo_medio_s']:.2f} s/imagen"
        )

    f1_cv = {}
    ruta_experimentos = MODELOS_OUTPUT_DIR / "experimentos.csv"
    with ruta_experimentos.open("r", newline="", encoding="utf-8") as fichero:
        for fila in csv.DictReader(fichero):
            if fila["experimento"] == "E4":
                f1_cv[fila["modelo"]] = float(fila["f1"])

    for fila in filas_resumen:
        modelo = fila["modelo"]
        if modelo not in f1_cv:
            raise KeyError(f"No se encontró el F1 E4 de {modelo} en {ruta_experimentos}.")
        fila["f1_cv_e4"] = f1_cv[modelo]
        fila["diferencia_f1_test_cv"] = fila["f1_test"] - f1_cv[modelo]

    filas_resumen.sort(key=itemgetter("f1_test"), reverse=True)
    guardar_csv(filas_imagen, CARPETA_RESULTADOS / "por_imagen.csv")
    guardar_csv(filas_resumen, CARPETA_RESULTADOS / "resumen.csv")
    guardar_csv(filas_variedad, CARPETA_RESULTADOS / "por_variedad.csv")
    guardar_csv(filas_parametros, CARPETA_RESULTADOS / "mejores_parametros_e4.csv")

    lineas = [
        "# Evaluación en el test externo",
        "",
        "Cada modelo se reconstruyó con el mejor E4 guardado en Optuna y se "
        "reentrenó con las 100 imágenes de desarrollo. Las 30 imágenes de test "
        "no se usaron para entrenar ni ajustar hiperparámetros.",
        "",
        f"La variedad se asignó solo para el desglose de métricas mediante la "
        f"mediana de a* de Lab en los píxeles de manzana de la máscara. "
        f"La frontera, calculada con desarrollo, fue a*={frontera:.1f} "
        f"(máximo amarillo={max(medianas_desarrollo['amarilla']):.1f}; "
        f"mínimo rojo={min(medianas_desarrollo['roja']):.1f}). "
        "Esta etiqueta no se entrega al modelo.",
        "",
        "Las métricas de test se calculan agrupando los píxeles/objetos de las "
        "30 imágenes; no son una media de pliegues.",
        "",
        tabla_markdown(
            filas_resumen,
            [
                "modelo",
                "f1_cv_e4",
                "f1_test",
                "diferencia_f1_test_cv",
                "precision",
                "recall",
                "f1_obj",
                "precision_obj",
                "recall_obj",
                "mae_conteo",
                "hausdorff",
                "tiempo_medio_s",
            ],
        ),
        "",
        "No se deben cambiar modelos ni hiperparámetros a partir de estos "
        "resultados; hacerlo convertiría el test en otro conjunto de validación.",
        "",
    ]
    guardar_markdown("\n".join(lineas), CARPETA_RESULTADOS / "resumen.md")
    guardar_csv(
        [
            {
                "frontera_a_lab": frontera,
                "maximo_amarilla_desarrollo": max(medianas_desarrollo["amarilla"]),
                "minimo_roja_desarrollo": min(medianas_desarrollo["roja"]),
            }
        ],
        CARPETA_RESULTADOS / "frontera_variedad.csv",
    )
    print(f"\nResultados guardados en: {CARPETA_RESULTADOS}")
    return filas_resumen


if __name__ == "__main__":
    ejecutar_test()
