"""Los cuatro experimentos de cada modelo (ESQUEMA_PROYECTO.md, §6.2).

| Experimento | Preprocesado | Hiperparámetros |
|---|---|---|
| E1 | P0: gris estándar, sin filtros | por defecto |
| E2 | P7: gris de manzana, sin filtros | por defecto |
| E3 | P0 | Optuna (modelo + postprocesado) |
| E4 | preprocesado ajustable | Optuna (preprocesado + modelo + postprocesado) |

En E4 Optuna elige también el preprocesado: el tipo de gris (estándar en RGB,
como P0, o gris de manzana, ponderado o retroproyección en Lab), un filtro
opcional y una corrección gamma opcional (notebook de preprocesado). Como
incluye la opción de E3, E4 puede llegar como mínimo a lo mismo que E3.

Optuna maximiza el F1 medio de los 5 pliegues. El primer intento es siempre la
configuración de referencia (ver `ModeloBase.intento_inicial`), para que la
búsqueda parta de lo que ya se sabe que funciona. En E4 se prueba además la
mejor configuración de E3 (gris estándar sin filtros). Tras cada pliegue informa
del F1 acumulado y el *pruner* corta los intentos que van claramente peor que
los anteriores. Al terminar, la mejor configuración se vuelve a evaluar con
`validacion_cruzada` para obtener todas las métricas.

Las búsquedas se guardan en resultados/modelos/optuna/<modelo>.db (SQLite, un
estudio por experimento). Si el estudio ya existe, solo se ejecutan los
intentos que falten hasta `n_intentos`, así que volver a ejecutar el notebook
no repite horas de búsqueda. **Si se cambia el código de un modelo, hay que
borrar su .db** para que la búsqueda se repita con el código nuevo.

Aviso: E3 y E4 eligen los hiperparámetros con los mismos pliegues con los que
se miden, así que su F1 es algo optimista. La medida limpia es el test externo.
"""

from __future__ import annotations

import time

import numpy as np
import optuna

from config import OPTUNA_DIR, RANDOM_SEED
from src.evaluacion import ajustar, metricas_de_confusion, predecir, sumar_confusion, validacion_cruzada
from src.metricas.pixel import confusion_counts
from src.preprocesado.contraste import correccion_gamma
from src.preprocesado.filtros import FILTROS
from src.preprocesado.pipelines import (
    RANGOS,
    RANGOS_PONDERADO,
    RANGOS_RETROPROYECCION,
    Paso,
    Pipeline,
    configuraciones,
    sugerir,
)

EXPERIMENTOS = {
    "E1": {"configuracion": "P0", "optuna": False, "descripcion": "Sin preprocesado, parámetros por defecto"},
    "E2": {"configuracion": "P7", "optuna": False, "descripcion": "Con preprocesado, parámetros por defecto"},
    "E3": {"configuracion": "P0", "optuna": True, "descripcion": "Sin preprocesado, parámetros de Optuna"},
    "E4": {"configuracion": None, "optuna": True, "descripcion": "Con preprocesado, parámetros de Optuna"},
}

optuna.logging.set_verbosity(optuna.logging.WARNING)


# --- Propuestas de Optuna -------------------------------------------------------
def proponer_preprocesado(trial) -> Pipeline:
    """Preprocesado ajustable de E4: tipo de gris, filtro opcional y gamma opcional."""
    pasos = []
    filtro = trial.suggest_categorical("pre_filtro", ["ninguno", "media", "gaussiano", "mediana", "bilateral"])
    if filtro != "ninguno":
        params = {}
        for parametro, rango in RANGOS[filtro].items():
            params[parametro] = sugerir(trial, "pre_" + filtro + "__" + parametro, rango)
        pasos.append(Paso(filtro, FILTROS[filtro], params))
    if trial.suggest_categorical("pre_usar_gamma", [False, True]):
        gamma = sugerir(trial, "pre_gamma__gamma", RANGOS["gamma"]["gamma"])
        pasos.append(Paso("gamma", correccion_gamma, {"gamma": gamma}))

    gris = trial.suggest_categorical("pre_gris", ["estandar", "manzana", "ponderado", "retroproyeccion"])
    # El gris estándar va con RGB (como P0); los demás, con Lab (como P7 y P8)
    espacio_color = "Lab"
    if gris == "estandar":
        espacio_color = "RGB"
    pipeline = Pipeline("E4", "Preprocesado elegido por Optuna", pasos, espacio_color=espacio_color, gris=gris)
    if gris == "ponderado":
        pipeline.peso_cr = sugerir(trial, "pre_ponderado__peso_cr", RANGOS_PONDERADO["peso_cr"])
    if gris == "retroproyeccion":
        pipeline.bins = sugerir(trial, "pre_retro__bins", RANGOS_RETROPROYECCION["bins"])
    return pipeline


def proponer(trial, clase_modelo, experimento: str):
    """Pipeline y modelo propuestos por Optuna para E3 o E4."""
    if experimento == "E4":
        pipeline = proponer_preprocesado(trial)
    else:
        pipeline = configuraciones()[EXPERIMENTOS[experimento]["configuracion"]]
    params, post_params = clase_modelo.espacio_busqueda(trial)
    return pipeline, clase_modelo(params, post_params)


def describir_preprocesado(pipeline: Pipeline) -> str:
    nombres = []
    for paso in pipeline.pasos:
        nombres.append(paso.nombre)
    if not nombres:
        nombres.append("sin filtros")
    return " + ".join(nombres) + " · gris " + pipeline.gris


# --- Evaluación por pliegues con pruning ----------------------------------------
def f1_de_pliegue(pipeline, modelo, muestras: dict, pliegue) -> float:
    """F1 de un pliegue (matriz de confusión sumada de sus imágenes de validación)."""
    entrenamiento = []
    for image_id in pliegue.train:
        entrenamiento.append(muestras[image_id])
    ajustar(pipeline, modelo, entrenamiento)
    filas = []
    for image_id in pliegue.validation:
        muestra = muestras[image_id]
        prediccion, _, _ = predecir(pipeline, modelo, muestra)
        filas.append(confusion_counts(muestra.mascara_original, prediccion))
    return metricas_de_confusion(sumar_confusion(filas))["f1"]


def crear_objetivo(clase_modelo, experimento: str, muestras: dict, pliegues):
    def objetivo(trial) -> float:
        pipeline, modelo = proponer(trial, clase_modelo, experimento)
        f1_pliegues = []
        for k in range(len(pliegues)):
            f1_pliegues.append(f1_de_pliegue(pipeline, modelo, muestras, pliegues[k]))
            trial.report(float(np.mean(f1_pliegues)), k)
            if trial.should_prune():
                raise optuna.TrialPruned()
        return float(np.mean(f1_pliegues))
    return objetivo


def almacen_optuna(clase_modelo) -> str:
    """Dirección de la base SQLite donde se guardan las búsquedas de un modelo."""
    OPTUNA_DIR.mkdir(parents=True, exist_ok=True)
    ruta = OPTUNA_DIR / (clase_modelo.nombre + ".db")
    return "sqlite:///" + ruta.as_posix()


def mejor_de_e3(clase_modelo, almacen: str) -> dict | None:
    """Mejores parámetros de E3 si ese estudio ya existe; None si no."""
    try:
        estudio = optuna.load_study(study_name="E3", storage=almacen)
    except KeyError:
        return None
    for intento in estudio.trials:
        if intento.state == optuna.trial.TrialState.COMPLETE:
            return dict(estudio.best_params)
    return None


def contar_intentos(estudio: optuna.Study, estado) -> int:
    total = 0
    for intento in estudio.trials:
        if intento.state == estado:
            total += 1
    return total


def optimizar(clase_modelo, experimento: str, muestras: dict, pliegues, n_intentos: int,
              semilla: int = RANDOM_SEED) -> optuna.Study:
    """Búsqueda de Optuna (TPE con semilla fija y pruning por mediana), guardada en SQLite."""
    almacen = almacen_optuna(clase_modelo)
    estudio = optuna.create_study(
        direction="maximize",
        sampler=optuna.samplers.TPESampler(seed=semilla),
        pruner=optuna.pruners.MedianPruner(n_startup_trials=5, n_warmup_steps=1),
        study_name=experimento,
        storage=almacen,
        load_if_exists=True,
    )
    # Primer intento: la configuración de referencia (parámetros iniciales del modelo,
    # postprocesado por defecto y, en E4, el preprocesado base P7: gris de manzana sin filtros)
    inicial = clase_modelo.intento_inicial()
    if experimento == "E4":
        inicial["pre_filtro"] = "ninguno"
        inicial["pre_usar_gamma"] = False
        inicial["pre_gris"] = "manzana"
    estudio.enqueue_trial(inicial, skip_if_exists=True)
    # En E4 también se prueba la mejor configuración de E3 (gris estándar, sin filtros)
    if experimento == "E4":
        desde_e3 = mejor_de_e3(clase_modelo, almacen)
        if desde_e3 is not None:
            desde_e3["pre_filtro"] = "ninguno"
            desde_e3["pre_usar_gamma"] = False
            desde_e3["pre_gris"] = "estandar"
            estudio.enqueue_trial(desde_e3, skip_if_exists=True)

    # Solo se ejecutan los intentos que faltan; los encolados se prueban siempre
    terminados = (contar_intentos(estudio, optuna.trial.TrialState.COMPLETE)
                  + contar_intentos(estudio, optuna.trial.TrialState.PRUNED))
    encolados = contar_intentos(estudio, optuna.trial.TrialState.WAITING)
    pendientes = max(n_intentos - terminados, encolados)
    if pendientes > 0:
        estudio.optimize(crear_objetivo(clase_modelo, experimento, muestras, pliegues), n_trials=pendientes)
    return estudio


def reconstruir(clase_modelo, experimento: str, parametros: dict):
    """Vuelve a crear el pipeline y el modelo de unos parámetros de Optuna."""
    return proponer(optuna.trial.FixedTrial(parametros), clase_modelo, experimento)


# --- Los cuatro experimentos ----------------------------------------------------
def ejecutar_experimento(clase_modelo, experimento: str, muestras: dict, pliegues, n_intentos: int) -> dict:
    """Ejecuta un experimento y devuelve un diccionario con el resultado y su resumen."""
    inicio = time.perf_counter()
    estudio = None
    if EXPERIMENTOS[experimento]["optuna"]:
        estudio = optimizar(clase_modelo, experimento, muestras, pliegues, n_intentos)
        pipeline, modelo = reconstruir(clase_modelo, experimento, estudio.best_params)
    else:
        pipeline = configuraciones()[EXPERIMENTOS[experimento]["configuracion"]]
        modelo = clase_modelo()
    resultado = validacion_cruzada(pipeline, modelo, muestras, pliegues)

    fila = {"modelo": clase_modelo.nombre, "experimento": experimento,
            "preprocesado": describir_preprocesado(pipeline)}
    fila.update(resultado.resumen)
    fila["segundos_total"] = time.perf_counter() - inicio
    if estudio is not None:
        completados = 0
        podados = 0
        for intento in estudio.trials:
            if intento.state == optuna.trial.TrialState.COMPLETE:
                completados += 1
            if intento.state == optuna.trial.TrialState.PRUNED:
                podados += 1
        fila["intentos_completados"] = completados
        fila["intentos_podados"] = podados
        fila["f1_optuna"] = estudio.best_value
    return {"fila": fila, "resultado": resultado, "estudio": estudio, "pipeline": pipeline, "modelo": modelo}


def ejecutar_modelo(clase_modelo, muestras: dict, pliegues, n_intentos: int,
                    experimentos: list | None = None) -> dict:
    """E1–E4 (o los indicados) de un modelo. Devuelve experimento -> salida de ejecutar_experimento."""
    if experimentos is None:
        experimentos = list(EXPERIMENTOS.keys())
    salidas = {}
    for experimento in experimentos:
        salidas[experimento] = ejecutar_experimento(clase_modelo, experimento, muestras, pliegues, n_intentos)
    return salidas


def entrenar_final(pipeline, modelo, muestras: dict) -> None:
    """Reentrena con las 100 imágenes antes de evaluar el test externo (una sola vez)."""
    todas = []
    for muestra in muestras.values():
        todas.append(muestra)
    ajustar(pipeline, modelo, todas)
