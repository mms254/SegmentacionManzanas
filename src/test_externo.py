"""Evaluación final, de una sola pasada, sobre el test externo (manzanas_test_set/).

Cada modelo se reconstruye con la mejor configuración de E4 guardada en su
búsqueda de Optuna (solo se lee la base de datos), se reentrena con las 100
imágenes de desarrollo y predice las 30 imágenes de test una sola vez. Las
imágenes de test no se usan para entrenar ni para elegir nada.

La variedad de cada imagen de test se asigna solo para desglosar los
resultados: con la mediana del canal a* de Lab en sus píxeles de manzana,
comparada con una frontera calculada en desarrollo. El modelo no la ve.
"""

import csv
import json

import cv2
import numpy as np
import optuna

from config import CACHE_DIR, MODELOS_OUTPUT_DIR, PROJECT_ROOT
from src.datos.loader import cargar_dataset
from src.evaluacion import preparar_muestras, predecir
from src.experimentos import almacen_optuna, describir_preprocesado, entrenar_final, reconstruir
from src.metricas.deteccion import fila_de_imagen, resumir_objetos
from src.metricas.pixel import metricas_de_confusion, metricas_pixel, sumar_conteos
from src.modelos import MODELOS
from src.visualizacion.tablas import guardar_csv

CARPETA_TEST = PROJECT_ROOT / "manzanas_test_set"
CARPETA_RESULTADOS = PROJECT_ROOT / "resultados" / "test"
MODELOS_A_EJECUTAR = ("m1", "m2", "m3", "m4", "m5", "m6", "m7")
VARIEDADES = ("amarilla", "roja")
# Columnas que solo sirven para sumar o para la curva y no van a las tablas resumen
COLUMNAS_INTERNAS = ("tp_obj", "fp_obj", "fn_obj", "f1_pixel")


# --- Variedad de las imágenes de test ---------------------------------------------
def mediana_a_manzana(dato):
    """Mediana del canal a* de Lab en los píxeles de manzana anotados."""
    lab = cv2.cvtColor(dato.imagen, cv2.COLOR_RGB2LAB)
    return float(np.median(lab[:, :, 1][dato.mascara]))


def frontera_variedad(datos_desarrollo):
    """Punto medio entre la mayor mediana de a* de las amarillas y la menor de las rojas de desarrollo."""
    amarillas = []
    rojas = []
    for dato in datos_desarrollo:
        if dato.variedad == "amarilla":
            amarillas.append(mediana_a_manzana(dato))
        else:
            rojas.append(mediana_a_manzana(dato))
    if max(amarillas) >= min(rojas):
        raise ValueError("Las medianas de a* de las dos variedades se solapan en desarrollo.")
    return (max(amarillas) + min(rojas)) / 2.0, max(amarillas), min(rojas)


def cargar_test(datos_desarrollo):
    """Carga el test, comprueba que no comparte imágenes con desarrollo y le asigna la variedad."""
    datos_test = cargar_dataset(CARPETA_TEST, CACHE_DIR.parent / "manzanas_test_set")
    ids_desarrollo = set()
    for dato in datos_desarrollo:
        ids_desarrollo.add(dato.id_imagen)
    frontera, maximo_amarilla, minimo_roja = frontera_variedad(datos_desarrollo)
    filas = []
    for dato in datos_test:
        if dato.id_imagen in ids_desarrollo:
            raise ValueError(f"{dato.id_imagen} está en desarrollo y en test.")
        valor = mediana_a_manzana(dato)
        if valor < frontera:
            dato.variedad = "amarilla"
        else:
            dato.variedad = "roja"
        filas.append({"id_imagen": dato.id_imagen, "variedad": dato.variedad, "mediana_a_lab": valor})
    frontera_info = {"frontera_a_lab": frontera, "maximo_amarilla_desarrollo": maximo_amarilla,
                     "minimo_roja_desarrollo": minimo_roja}
    return datos_test, filas, frontera_info


# --- Predicción y métricas -----------------------------------------------------------
def predecir_test(nombre_modelo, muestras_desarrollo, muestras_test):
    """Reentrena el mejor E4 de un modelo con desarrollo y predice el test.

    Devuelve el estudio de Optuna, el preprocesado, y un diccionario
    id_imagen → (máscara predicha, mapa de puntuación, segundos), a resolución original.
    """
    clase = MODELOS[nombre_modelo]
    estudio = optuna.load_study(study_name="E4", storage=almacen_optuna(clase))
    pipeline, modelo = reconstruir(clase, "E4", estudio.best_params)
    entrenar_final(pipeline, modelo, muestras_desarrollo)
    predicciones = {}
    for id_imagen in sorted(muestras_test):
        predicciones[id_imagen] = predecir(pipeline, modelo, muestras_test[id_imagen])
    return estudio, pipeline, predicciones


def filas_de_modelo(nombre_modelo, muestras_test, predicciones):
    """Una fila por imagen de test con las métricas de píxel y por objeto."""
    filas = []
    for id_imagen in sorted(muestras_test):
        muestra = muestras_test[id_imagen]
        prediccion, puntuacion, segundos = predicciones[id_imagen]
        fila = {"clave": nombre_modelo, "modelo": MODELOS[nombre_modelo].nombre, "id_imagen": id_imagen,
                "variedad": muestra.variedad, "tiempo_s": segundos}
        fila.update(metricas_pixel(muestra.mascara_original, prediccion))
        fila.update(fila_de_imagen(muestra.mascara_original, prediccion))
        filas.append(fila)
    return filas


def resumir(filas):
    """Métricas de píxel con la matriz de confusión sumada, métricas por objeto y tiempo medio."""
    resumen = metricas_de_confusion(sumar_conteos(filas))
    objetos = resumir_objetos(filas)
    for clave in objetos:
        if clave not in COLUMNAS_INTERNAS:
            resumen[clave] = objetos[clave]
    tiempos = []
    for fila in filas:
        tiempos.append(fila["tiempo_s"])
    resumen["tiempo_medio_s"] = float(np.mean(tiempos))
    resumen["n_imagenes"] = len(filas)
    return resumen


def leer_f1_validacion():
    """F1 de E4 en validación cruzada de cada modelo (resultados/modelos/experimentos.csv)."""
    f1 = {}
    with (MODELOS_OUTPUT_DIR / "experimentos.csv").open(encoding="utf-8") as fichero:
        for fila in csv.DictReader(fichero):
            if fila["experimento"] == "E4":
                f1[fila["modelo"]] = float(fila["f1"])
    return f1


def ejecutar_test():
    """Evalúa los siete modelos en el test y guarda las tablas en resultados/test/.

    Devuelve un diccionario con las filas por imagen, el resumen de cada modelo,
    el desglose por variedad, las predicciones (para las figuras del notebook),
    las muestras de test y la frontera de variedad.
    """
    datos_desarrollo = cargar_dataset()
    datos_test, filas_variedad_test, frontera_info = cargar_test(datos_desarrollo)
    muestras_desarrollo = preparar_muestras(datos_desarrollo)
    muestras_test = preparar_muestras(datos_test)
    f1_validacion = leer_f1_validacion()

    filas_imagen = []
    filas_resumen = []
    filas_por_variedad = []
    filas_parametros = []
    predicciones = {}
    for nombre_modelo in MODELOS_A_EJECUTAR:
        clase = MODELOS[nombre_modelo]
        estudio, pipeline, predicciones_modelo = predecir_test(nombre_modelo, muestras_desarrollo, muestras_test)
        predicciones[nombre_modelo] = predicciones_modelo
        filas = filas_de_modelo(nombre_modelo, muestras_test, predicciones_modelo)
        filas_imagen.extend(filas)

        fila_resumen = {"clave": nombre_modelo, "modelo": clase.nombre,
                        "preprocesado": describir_preprocesado(pipeline),
                        "f1_cv_e4": f1_validacion[clase.nombre]}
        fila_resumen.update(resumir(filas))
        fila_resumen["diferencia_f1_test_cv"] = fila_resumen["f1"] - fila_resumen["f1_cv_e4"]
        filas_resumen.append(fila_resumen)

        for variedad in VARIEDADES:
            filas_variedad = []
            for fila in filas:
                if fila["variedad"] == variedad:
                    filas_variedad.append(fila)
            if len(filas_variedad) > 0:
                fila_variedad = {"modelo": clase.nombre, "variedad": variedad}
                fila_variedad.update(resumir(filas_variedad))
                filas_por_variedad.append(fila_variedad)

        filas_parametros.append({"modelo": clase.nombre, "f1_optuna_cv": float(estudio.best_value),
                                 "parametros_e4": json.dumps(estudio.best_params, ensure_ascii=False,
                                                             sort_keys=True)})
        print(f"{clase.nombre:<18} F1 píxel {fila_resumen['f1']:.3f} · F1 manzanas {fila_resumen['f1_obj']:.3f} · "
              f"MAE conteo {fila_resumen['mae_conteo']:.1f} · {fila_resumen['tiempo_medio_s']:.2f} s/imagen",
              flush=True)

    CARPETA_RESULTADOS.mkdir(parents=True, exist_ok=True)
    guardar_csv(filas_variedad_test, CARPETA_RESULTADOS / "variedades_test.csv")
    guardar_csv([frontera_info], CARPETA_RESULTADOS / "frontera_variedad.csv")
    guardar_csv(filas_imagen, CARPETA_RESULTADOS / "por_imagen.csv")
    guardar_csv(filas_resumen, CARPETA_RESULTADOS / "resumen.csv")
    guardar_csv(filas_por_variedad, CARPETA_RESULTADOS / "por_variedad.csv")
    guardar_csv(filas_parametros, CARPETA_RESULTADOS / "mejores_parametros_e4.csv")
    return {
        "filas_imagen": filas_imagen,
        "resumen": filas_resumen,
        "por_variedad": filas_por_variedad,
        "predicciones": predicciones,
        "muestras": muestras_test,
        "datos": datos_test,
        "frontera": frontera_info,
    }
