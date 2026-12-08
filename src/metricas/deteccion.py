"""Métricas por objeto: cuántas manzanas se encuentran, no cuántos píxeles se aciertan.

1. Separar las manzanas de la máscara real y de la predicha. La medida
   principal usa las componentes conexas (8-vecindad). Como variante se usa
   watershed sobre la transformada de distancia (`separar_manzanas` del
   postprocesado), que separa las manzanas que se tocan. El watershed no siempre
   corta igual la máscara real y la predicha, y con manzanas de r ≈ 12 px eso
   basta para romper parejas: una predicción casi perfecta (la máscara real
   erosionada 2 px) baja de F1 0,77 a 0,71 al usarlo. Por eso es la variante y
   no la medida principal.
2. IoU entre cada manzana real y cada predicha:
   IoU = |A ∩ B| / |A U B| = TP / (TP + FP + FN), con los píxeles de las dos manzanas.
3. Emparejar una manzana predicha con una real si su IoU ≥ 0,5. Las parejas
   se recorren de mayor a menor IoU y cada manzana se usa una sola vez. Con un
   umbral >= 0,5 el emparejamiento es además único: si IoU(P, R) > 0,5, más de la
   mitad de P está dentro de R, y eso solo puede pasar con una manzana real.
   Como el umbral es arbitrario, también se mide el F1 con umbrales de 0,1 a 0,9.
4. Detección: cada pareja es un verdadero positivo, cada manzana predicha
   sin pareja un falso positivo y cada real sin pareja un falso negativo. Con
   ellos se calculan la precisión, el recall y el F1 de manzanas.
5. Conteo: error = nº predicho - nº real en cada imagen. Se da su media en
   valor absoluto (MAE) y con signo (sesgo: > 0 si el modelo cuenta de más).
6. Contornos: distancia de Hausdorff entre el contorno de cada manzana real
   y el de su pareja predicha: la mayor distancia de un punto de un contorno al
   punto más cercano del otro, en los dos sentidos. El contorno es el gradiente
   morfológico interior (máscara - erosión) y las distancias salen de la
   transformada de distancia.

Las distancias están en píxeles de la imagen que se pase (en la evaluación, la
resolución original, donde una manzana tiene r ≈ 12 px).
"""

import copy

import cv2
import numpy as np

from src.evaluacion import ajustar, predecir
from src.metricas.pixel import dividir, metricas_pixel
from src.preprocesado.postprocesado import separar_manzanas

UMBRAL_IOU = 0.5
UMBRALES_CURVA = (0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9)
METRICAS_OBJETO = ("f1_obj", "precision_obj", "recall_obj", "mae_conteo", "sesgo_conteo",
                   "iou_parejas", "hausdorff", "f1_obj_ws", "mae_conteo_ws", "f1_pixel")


def media_o_nan(valores):
    if len(valores) == 0:
        return float("nan")
    return float(np.mean(valores))


# --- 1. Separar las manzanas ----------------------------------------------------
def etiquetar_manzanas(mascara, separar=False, fraccion_nucleo=0.5):
    """Imagen de etiquetas (0 = fondo, 1..n = manzanas) y número de manzanas n.

    Con `separar=False` se usan las componentes conexas (8-vecindad); con
    `separar=True`, el watershed de `separar_manzanas`. Las etiquetas se
    renumeran 1..n sin huecos.
    """
    mascara = np.asarray(mascara, dtype=bool)
    if separar:
        etiquetas = separar_manzanas(mascara, fraccion_nucleo)
    else:
        _, etiquetas = cv2.connectedComponents(mascara.astype(np.uint8), connectivity=8)
    valores = np.unique(etiquetas)
    valores = valores[valores > 0]
    renumeracion = np.zeros(int(etiquetas.max()) + 1, dtype=np.int32)
    renumeracion[valores] = np.arange(1, len(valores) + 1, dtype=np.int32)
    return renumeracion[etiquetas], len(valores)


# --- 2. IoU entre todas las manzanas reales y predichas -------------------------
def matriz_iou(etiquetas_reales, n_reales, etiquetas_predichas, n_predichas):
    """Matriz n_reales x n_predichas con el IoU de cada par de manzanas.

    La intersección de todos los pares sale de un solo histograma conjunto de
    las dos imágenes de etiquetas: cada píxel suma 1 en la casilla
    (etiqueta real, etiqueta predicha).
    """
    reales = np.asarray(etiquetas_reales).reshape(-1).astype(np.int64)
    predichas = np.asarray(etiquetas_predichas).reshape(-1).astype(np.int64)
    conjunto = np.bincount(reales * (n_predichas + 1) + predichas,
                           minlength=(n_reales + 1) * (n_predichas + 1))
    conjunto = conjunto.reshape(n_reales + 1, n_predichas + 1)
    interseccion = conjunto[1:, 1:].astype(np.float64)
    area_reales = conjunto[1:, :].sum(axis=1).astype(np.float64)
    area_predichas = conjunto[:, 1:].sum(axis=0).astype(np.float64)
    union = area_reales[:, None] + area_predichas[None, :] - interseccion
    iou = np.zeros_like(interseccion)
    con_union = union > 0
    iou[con_union] = interseccion[con_union] / union[con_union]
    return iou


# --- 3. Emparejamiento ----------------------------------------------------------
def emparejar(iou, umbral=UMBRAL_IOU):
    """Parejas (real, predicha, IoU) con IoU ≥ umbral, de mayor a menor IoU y sin repetir manzanas."""
    filas, columnas = np.nonzero(iou >= umbral)
    valores = iou[filas, columnas]
    orden = np.argsort(-valores, kind="stable")
    usadas_reales = set()
    usadas_predichas = set()
    parejas = []
    for k in orden:
        real = int(filas[k])
        predicha = int(columnas[k])
        if real in usadas_reales or predicha in usadas_predichas:
            continue
        usadas_reales.add(real)
        usadas_predichas.add(predicha)
        parejas.append((real, predicha, float(valores[k])))
    return parejas


# --- 6. Contornos y distancia de Hausdorff --------------------------------------
def contorno(mascara):
    """Píxeles del borde interior: máscara - erosión 3x3 (gradiente morfológico interior).

    Se añade un marco de ceros antes de erosionar: OpenCV trata lo que queda
    fuera de la imagen como primer plano al erosionar, y sin el marco una
    manzana que toca el borde del recorte perdería esa parte del contorno (y una
    región de un solo píxel no tendría contorno).
    """
    mascara = np.asarray(mascara, dtype=np.uint8)
    con_marco = cv2.copyMakeBorder(mascara, 1, 1, 1, 1, cv2.BORDER_CONSTANT, value=0)
    erosionada = cv2.erode(con_marco, np.ones((3, 3), np.uint8))[1:-1, 1:-1]
    return (mascara > 0) & (erosionada == 0)


def distancia_a(borde):
    """Distancia euclídea de cada píxel al píxel de `borde` más cercano (transformada de distancia)."""
    # distanceTransform mide la distancia al píxel 0 más cercano: el borde se pone a 0
    return cv2.distanceTransform((~borde).astype(np.uint8), cv2.DIST_L2, cv2.DIST_MASK_PRECISE)


def distancia_hausdorff(mascara_a, mascara_b):
    """Distancia de Hausdorff entre los contornos de dos máscaras booleanas (en píxeles).

    H(A, B) = max( max_{a∈A} min_{b∈B} d(a, b), max_{b∈B} min_{a∈A} d(a, b) ).
    Solo se trabaja en el recuadro que contiene las dos máscaras: todos los
    puntos de los dos contornos están dentro y la distancia es la misma.
    Devuelve NaN si alguna máscara está vacía.
    """
    mascara_a = np.asarray(mascara_a, dtype=bool)
    mascara_b = np.asarray(mascara_b, dtype=bool)
    if not mascara_a.any() or not mascara_b.any():
        return float("nan")
    filas, columnas = np.nonzero(mascara_a | mascara_b)
    arriba = max(int(filas.min()) - 1, 0)
    abajo = int(filas.max()) + 2
    izquierda = max(int(columnas.min()) - 1, 0)
    derecha = int(columnas.max()) + 2
    borde_a = contorno(mascara_a[arriba:abajo, izquierda:derecha])
    borde_b = contorno(mascara_b[arriba:abajo, izquierda:derecha])
    de_a_hacia_b = float(distancia_a(borde_b)[borde_a].max())
    de_b_hacia_a = float(distancia_a(borde_a)[borde_b].max())
    return max(de_a_hacia_b, de_b_hacia_a)


def recuadros(etiquetas, n):
    """Recuadro (fila0, fila1, columna0, columna1) de cada etiqueta 1..n, para no recorrer la imagen entera."""
    resultado = {}
    filas, columnas = np.nonzero(etiquetas)
    valores = etiquetas[filas, columnas]
    for etiqueta in range(1, n + 1):
        dentro = valores == etiqueta
        if not dentro.any():
            continue
        resultado[etiqueta] = (int(filas[dentro].min()), int(filas[dentro].max()) + 1,
                               int(columnas[dentro].min()), int(columnas[dentro].max()) + 1)
    return resultado


def hausdorff_pareja(etiquetas_reales, real, cuadro_real, etiquetas_predichas, predicha, cuadro_predicha):
    """Hausdorff entre una manzana real y su pareja predicha, recortando al recuadro de las dos."""
    fila0 = min(cuadro_real[0], cuadro_predicha[0])
    fila1 = max(cuadro_real[1], cuadro_predicha[1])
    columna0 = min(cuadro_real[2], cuadro_predicha[2])
    columna1 = max(cuadro_real[3], cuadro_predicha[3])
    mascara_real = etiquetas_reales[fila0:fila1, columna0:columna1] == real
    mascara_predicha = etiquetas_predichas[fila0:fila1, columna0:columna1] == predicha
    return distancia_hausdorff(mascara_real, mascara_predicha)


# --- Métricas de una imagen -----------------------------------------------------
def metricas_objeto(verdad, prediccion, umbral_iou=UMBRAL_IOU, separar=False, fraccion_nucleo=0.5):
    """Métricas por objeto de una imagen (máscaras booleanas de la misma forma).

    Devuelve el número de manzanas reales y predichas, los verdaderos y falsos
    positivos y negativos de manzanas, la precisión, el recall y el F1 de
    detección, el error de conteo, y el IoU y la distancia de Hausdorff medios de
    las parejas (NaN si no hay parejas). `suma_iou` y `suma_hausdorff` sirven
    para promediar por pareja al juntar imágenes. `iou` es la matriz de IoU, para
    poder emparejar con otros umbrales sin recalcularla.
    """
    verdad = np.asarray(verdad, dtype=bool)
    prediccion = np.asarray(prediccion, dtype=bool)
    if verdad.shape != prediccion.shape:
        raise ValueError(f"Formas distintas: {verdad.shape} y {prediccion.shape}")
    etiquetas_reales, n_reales = etiquetar_manzanas(verdad, separar, fraccion_nucleo)
    etiquetas_predichas, n_predichas = etiquetar_manzanas(prediccion, separar, fraccion_nucleo)

    iou = matriz_iou(etiquetas_reales, n_reales, etiquetas_predichas, n_predichas)
    parejas = emparejar(iou, umbral_iou)

    cuadros_reales = recuadros(etiquetas_reales, n_reales)
    cuadros_predichos = recuadros(etiquetas_predichas, n_predichas)
    suma_iou = 0.0
    suma_hausdorff = 0.0
    hausdorff_max = float("nan")
    for real, predicha, valor_iou in parejas:
        # Los índices de la matriz empiezan en 0; las etiquetas, en 1
        distancia = hausdorff_pareja(etiquetas_reales, real + 1, cuadros_reales[real + 1],
                                     etiquetas_predichas, predicha + 1, cuadros_predichos[predicha + 1])
        suma_iou += valor_iou
        suma_hausdorff += distancia
        if np.isnan(hausdorff_max) or distancia > hausdorff_max:
            hausdorff_max = distancia

    tp = len(parejas)
    fp = n_predichas - tp
    fn = n_reales - tp
    fila = {
        "n_reales": n_reales,
        "n_predichas": n_predichas,
        "tp_obj": tp,
        "fp_obj": fp,
        "fn_obj": fn,
        "precision_obj": dividir(tp, tp + fp),
        "recall_obj": dividir(tp, tp + fn),
        "f1_obj": dividir(2 * tp, 2 * tp + fp + fn),
        "error_conteo": n_predichas - n_reales,
        "error_conteo_abs": abs(n_predichas - n_reales),
        "iou_parejas": float("nan"),
        "hausdorff": float("nan"),
        "hausdorff_max": hausdorff_max,
        "suma_iou": suma_iou,
        "suma_hausdorff": suma_hausdorff,
        "iou": iou,
    }
    if tp > 0:
        fila["iou_parejas"] = suma_iou / tp
        fila["hausdorff"] = suma_hausdorff / tp
    return fila


def clave_umbral(umbral):
    """Sufijo de las columnas de la curva: 0,3 --> "u30"."""
    return "u" + str(int(round(umbral * 100)))


def fila_de_imagen(verdad, prediccion):
    """Todas las medidas por objeto de una imagen, para guardarlas en una fila.

    - Medida principal: componentes conexas e IoU >= 0,5.
    - Variante con watershed (sufijo `_ws`).
    - Verdaderos y falsos positivos y negativos con cada umbral de UMBRALES_CURVA
      (sufijo `_u10` ... `_u90`), para la curva de sensibilidad al umbral.
    - El F1 de píxel y la matriz de confusión de píxel, para sumarla al juntar imágenes.
    """
    principal = metricas_objeto(verdad, prediccion, separar=False)
    iou = principal.pop("iou")
    fila = dict(principal)
    for umbral in UMBRALES_CURVA:
        tp = len(emparejar(iou, umbral))
        sufijo = clave_umbral(umbral)
        fila["tp_obj_" + sufijo] = tp
        fila["fp_obj_" + sufijo] = principal["n_predichas"] - tp
        fila["fn_obj_" + sufijo] = principal["n_reales"] - tp

    watershed = metricas_objeto(verdad, prediccion, separar=True)
    fila["n_reales_ws"] = watershed["n_reales"]
    fila["n_predichas_ws"] = watershed["n_predichas"]
    fila["tp_obj_ws"] = watershed["tp_obj"]
    fila["fp_obj_ws"] = watershed["fp_obj"]
    fila["fn_obj_ws"] = watershed["fn_obj"]
    fila["error_conteo_ws"] = watershed["error_conteo"]

    pixel = metricas_pixel(verdad, prediccion)
    fila["f1_pixel"] = pixel["f1"]
    fila["tp_pixel"] = pixel["tp"]
    fila["fp_pixel"] = pixel["fp"]
    fila["fn_pixel"] = pixel["fn"]
    return fila


# --- Varias imágenes ------------------------------------------------------------
def resumir_objetos(filas):
    """Junta las filas de varias imágenes.

    Detección: se suman los verdaderos y falsos positivos y negativos de todas
    las imágenes (igual que la matriz de confusión en las métricas de píxel).
    Conteo: media del error absoluto (MAE) y con signo (sesgo) por imagen.
    IoU y Hausdorff: media sobre todas las parejas.
    """
    tp = 0
    fp = 0
    fn = 0
    tp_ws = 0
    fp_ws = 0
    fn_ws = 0
    suma_iou = 0.0
    suma_hausdorff = 0.0
    hausdorff_max = float("nan")
    tp_pixel = 0
    fp_pixel = 0
    fn_pixel = 0
    errores = []
    errores_absolutos = []
    errores_absolutos_ws = []
    for fila in filas:
        tp += fila["tp_obj"]
        fp += fila["fp_obj"]
        fn += fila["fn_obj"]
        tp_ws += fila["tp_obj_ws"]
        fp_ws += fila["fp_obj_ws"]
        fn_ws += fila["fn_obj_ws"]
        tp_pixel += fila["tp_pixel"]
        fp_pixel += fila["fp_pixel"]
        fn_pixel += fila["fn_pixel"]
        suma_iou += fila["suma_iou"]
        suma_hausdorff += fila["suma_hausdorff"]
        maximo_fila = fila["hausdorff_max"]
        if not np.isnan(maximo_fila):
            if np.isnan(hausdorff_max) or maximo_fila > hausdorff_max:
                hausdorff_max = maximo_fila
        errores.append(fila["error_conteo"])
        errores_absolutos.append(abs(fila["error_conteo"]))
        errores_absolutos_ws.append(abs(fila["error_conteo_ws"]))
    resumen = {
        "tp_obj": tp,
        "fp_obj": fp,
        "fn_obj": fn,
        "precision_obj": dividir(tp, tp + fp),
        "recall_obj": dividir(tp, tp + fn),
        "f1_obj": dividir(2 * tp, 2 * tp + fp + fn),
        "mae_conteo": media_o_nan(errores_absolutos),
        "sesgo_conteo": media_o_nan(errores),
        "iou_parejas": float("nan"),
        "hausdorff": float("nan"),
        "hausdorff_max": hausdorff_max,
        "f1_obj_ws": dividir(2 * tp_ws, 2 * tp_ws + fp_ws + fn_ws),
        "mae_conteo_ws": media_o_nan(errores_absolutos_ws),
        # F1 de píxel con la matriz de confusión sumada, como en validacion_cruzada
        "f1_pixel": dividir(2 * tp_pixel, 2 * tp_pixel + fp_pixel + fn_pixel),
    }
    if tp > 0:
        resumen["iou_parejas"] = suma_iou / tp
        resumen["hausdorff"] = suma_hausdorff / tp
    return resumen


def curva_umbral(filas):
    """F1 de manzanas con cada umbral de IoU de UMBRALES_CURVA, juntando las filas de varias imágenes."""
    curva = []
    for umbral in UMBRALES_CURVA:
        sufijo = clave_umbral(umbral)
        tp = 0
        fp = 0
        fn = 0
        for fila in filas:
            tp += fila["tp_obj_" + sufijo]
            fp += fila["fp_obj_" + sufijo]
            fn += fila["fn_obj_" + sufijo]
        curva.append((umbral, dividir(2 * tp, 2 * tp + fp + fn)))
    return curva


def resumen_por_variedad(filas):
    """F1 de detección y MAE de conteo de cada variedad."""
    resultado = {}
    for variedad in ("amarilla", "roja"):
        filas_variedad = []
        for fila in filas:
            if fila.get("variedad") == variedad:
                filas_variedad.append(fila)
        if len(filas_variedad) > 0:
            resumen = resumir_objetos(filas_variedad)
            resultado["f1_obj_" + variedad] = resumen["f1_obj"]
            resultado["mae_conteo_" + variedad] = resumen["mae_conteo"]
    return resultado


def metricas_objeto_imagenes(verdades, predicciones, ids=None, variedades=None):
    """Métricas por objeto de una lista de imágenes (por ejemplo, el test externo).

    Devuelve (filas, resumen): una fila por imagen y el resumen de todas, más
    `f1_obj_<variedad>` y `mae_conteo_<variedad>` si se dan las variedades.
    """
    filas = []
    for k in range(len(verdades)):
        fila = {}
        if ids is not None:
            fila["id_imagen"] = ids[k]
        if variedades is not None:
            fila["variedad"] = variedades[k]
        fila.update(fila_de_imagen(verdades[k], predicciones[k]))
        filas.append(fila)
    resumen = resumir_objetos(filas)
    if variedades is not None:
        resumen.update(resumen_por_variedad(filas))
    return filas, resumen


# --- Validación cruzada ---------------------------------------------------------
class ResultadoObjetos:
    def __init__(self):
        self.filas = []          # una por imagen
        self.resumen = {}        # una fila para la tabla
        self.por_pliegue = {}    # métrica --> lista con un valor por pliegue


def objetos_validacion_cruzada(pipeline, modelo, muestras, pliegues):
    """Métricas por objeto con los mismos pliegues y el mismo flujo que `validacion_cruzada`.

    En cada pliegue se ajustan copias del preprocesado y del modelo con sus 80
    imágenes y se predicen las 20 de validación a resolución original (con
    `ajustar` y `predecir` de src/evaluacion.py). Cada imagen se predice con el
    modelo que no la ha visto. El resumen da la media ± desviación de los
    pliegues y el resultado por variedad.
    """
    resultado = ResultadoObjetos()
    for metrica in METRICAS_OBJETO:
        resultado.por_pliegue[metrica] = []

    for numero_pliegue in range(len(pliegues)):
        pliegue = pliegues[numero_pliegue]
        pipeline_pliegue = copy.deepcopy(pipeline)
        modelo_pliegue = copy.deepcopy(modelo)
        entrenamiento = []
        for id_imagen in pliegue.entrenamiento:
            entrenamiento.append(muestras[id_imagen])
        ajustar(pipeline_pliegue, modelo_pliegue, entrenamiento)

        filas_pliegue = []
        for id_imagen in pliegue.validacion:
            muestra = muestras[id_imagen]
            prediccion, _, _ = predecir(pipeline_pliegue, modelo_pliegue, muestra)
            fila = {"pliegue": numero_pliegue, "id_imagen": id_imagen, "variedad": muestra.variedad}
            fila.update(fila_de_imagen(muestra.mascara_original, prediccion))
            filas_pliegue.append(fila)

        resumen_pliegue = resumir_objetos(filas_pliegue)
        for metrica in METRICAS_OBJETO:
            resultado.por_pliegue[metrica].append(resumen_pliegue[metrica])
        resultado.filas.extend(filas_pliegue)

    for metrica in METRICAS_OBJETO:
        valores = np.asarray(resultado.por_pliegue[metrica], dtype=np.float64)
        resultado.resumen[metrica] = float(np.nanmean(valores))
        resultado.resumen[metrica + "_std"] = float(np.nanstd(valores))
    resultado.resumen.update(resumen_por_variedad(resultado.filas))
    return resultado
