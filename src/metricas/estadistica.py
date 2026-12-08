"""Comparación estadística de dos modelos con el test de rangos con signo de Wilcoxon.

Se compara el F1 de las mismas imágenes con dos modelos (o dos experimentos).
Son medidas emparejadas y no hay motivo para suponer que sus diferencias sigan
una normal, así que se usa un test no paramétrico: el de rangos con signo de
Wilcoxon, el recomendado para comparar clasificadores en varios conjuntos.

1. Se calcula la diferencia de cada imagen, d = F1_A - F1_B, y se descartan las
   que valen 0 (las dos predicciones aciertan igual).
2. Se ordenan los |d| de menor a mayor y se les da un rango (1, 2, …); los
   empates reciben el rango medio.
3. W+ es la suma de los rangos de las diferencias positivas. Si los dos modelos
   fueran iguales, W+ valdría de media n(n+1)/4.
4. Con n diferencias, W+ se aproxima por una normal de media n(n+1)/4 y varianza
   n(n+1)(2n+1)/24, a la que se resta Σ(t³ − t)/48 por cada grupo de t empates.
   Con la corrección de continuidad, z = (W+ − media ∓ 0,5) / desviación.
5. El valor p bilateral es 2·P(Z >= |z|) = erfc(|z| / √2).

La aproximación normal es buena a partir de unas 20 diferencias; aquí hay 100
imágenes en validación cruzada y 30 en el test. Para tamaños pequeños,
`p_exacto` calcula el valor exacto enumerando todas las combinaciones de
signos, y sirve para comprobar la aproximación.

Al hacer muchas comparaciones a la vez, alguna saldría significativa por azar,
así que los valores p se corrigen con el método de Holm (`holm`).
"""

import itertools
import math

import numpy as np

TOLERANCIA_CERO = 1e-12


def rangos_medios(valores):
    """Rango de cada valor (1 = el menor); los empates reciben el rango medio."""
    valores = np.asarray(valores, dtype=np.float64)
    orden = np.argsort(valores, kind="stable")
    rangos = np.empty(len(valores), dtype=np.float64)
    inicio = 0
    while inicio < len(valores):
        fin = inicio
        while fin + 1 < len(valores) and valores[orden[fin + 1]] == valores[orden[inicio]]:
            fin += 1
        # Las posiciones inicio..fin tienen el mismo valor: rango medio de (inicio+1)..(fin+1)
        rangos[orden[inicio:fin + 1]] = (inicio + fin) / 2.0 + 1.0
        inicio = fin + 1
    return rangos


def tamanos_empates(valores):
    """Número de valores de cada grupo de empates (solo grupos de 2 o más)."""
    _, cuentas = np.unique(np.asarray(valores, dtype=np.float64), return_counts=True)
    return cuentas[cuentas > 1]


def wilcoxon(a, b):
    """Test de rangos con signo de Wilcoxon de dos muestras emparejadas.

    Devuelve un diccionario con el número de pares, el de diferencias distintas
    de cero, cuántas veces gana cada uno, la mediana de las diferencias, W+, z,
    el valor p bilateral y el tamaño del efecto r = |z| / √n.
    """
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    if a.shape != b.shape:
        raise ValueError("Las dos muestras deben tener el mismo número de pares.")
    diferencias = a - b
    no_nulas = diferencias[np.abs(diferencias) > TOLERANCIA_CERO]
    n = len(no_nulas)
    resultado = {
        "n_pares": len(diferencias),
        "n_distintas": n,
        "gana_a": int(np.sum(no_nulas > 0)),
        "gana_b": int(np.sum(no_nulas < 0)),
        "media_a": float(np.mean(a)),
        "media_b": float(np.mean(b)),
        "mediana_diferencia": float(np.median(diferencias)),
        "w_mas": float("nan"),
        "z": float("nan"),
        "p": 1.0,
        "efecto_r": 0.0,
    }
    if n == 0:
        return resultado

    rangos = rangos_medios(np.abs(no_nulas))
    w_mas = float(np.sum(rangos[no_nulas > 0]))
    media = n * (n + 1) / 4.0
    varianza = n * (n + 1) * (2 * n + 1) / 24.0
    for t in tamanos_empates(np.abs(no_nulas)):
        varianza -= (t ** 3 - t) / 48.0
    desviacion = math.sqrt(varianza)
    # Corrección de continuidad: se acerca W+ medio punto a la media
    correccion = 0.0
    if w_mas > media:
        correccion = -0.5
    if w_mas < media:
        correccion = 0.5
    z = (w_mas - media + correccion) / desviacion
    resultado["w_mas"] = w_mas
    resultado["z"] = z
    resultado["p"] = math.erfc(abs(z) / math.sqrt(2.0))
    resultado["efecto_r"] = abs(z) / math.sqrt(n)
    return resultado


def p_exacto(a, b):
    """Valor p bilateral exacto, enumerando las 2^n combinaciones de signos (solo para n pequeño).

    Si los dos modelos son iguales, cada diferencia es tan probable positiva
    como negativa: se cuentan las combinaciones de signos con un W+ al menos
    tan alejado de la media como el observado.
    """
    diferencias = np.asarray(a, dtype=np.float64) - np.asarray(b, dtype=np.float64)
    no_nulas = diferencias[np.abs(diferencias) > TOLERANCIA_CERO]
    n = len(no_nulas)
    if n > 20:
        raise ValueError("La enumeración exacta solo es viable con 20 diferencias o menos.")
    rangos = rangos_medios(np.abs(no_nulas))
    observado = float(np.sum(rangos[no_nulas > 0]))
    media = n * (n + 1) / 4.0
    distancia_observada = abs(observado - media)
    extremos = 0
    total = 0
    for signos in itertools.product((0, 1), repeat=n):
        w_mas = float(np.sum(rangos[np.asarray(signos, dtype=bool)]))
        if abs(w_mas - media) >= distancia_observada - 1e-9:
            extremos += 1
        total += 1
    return extremos / total


def holm(valores_p):
    """Valores p corregidos por comparaciones múltiples con el método de Holm.

    Se ordenan de menor a mayor; el k-ésimo (empezando en 0) se multiplica por
    (m - k) y se obliga a que la secuencia no baje. Controla la probabilidad de
    dar por significativa alguna diferencia que no lo es.
    """
    valores_p = np.asarray(valores_p, dtype=np.float64)
    m = len(valores_p)
    orden = np.argsort(valores_p, kind="stable")
    corregidos = np.empty(m, dtype=np.float64)
    maximo = 0.0
    for posicion in range(m):
        indice = orden[posicion]
        valor = min(1.0, (m - posicion) * valores_p[indice])
        maximo = max(maximo, valor)
        corregidos[indice] = maximo
    return corregidos


def comparar(pares, nivel=0.05):
    """Aplica Wilcoxon a varias comparaciones y corrige los valores p con Holm.

    `pares` es una lista de (nombre_a, valores_a, nombre_b, valores_b). Devuelve
    una fila por comparación, con el valor p sin corregir y corregido y si la
    diferencia es significativa al nivel indicado.
    """
    filas = []
    for nombre_a, valores_a, nombre_b, valores_b in pares:
        fila = {"a": nombre_a, "b": nombre_b}
        fila.update(wilcoxon(valores_a, valores_b))
        filas.append(fila)
    valores_p = []
    for fila in filas:
        valores_p.append(fila["p"])
    corregidos = holm(valores_p)
    for k in range(len(filas)):
        filas[k]["p_holm"] = float(corregidos[k])
        filas[k]["significativa"] = bool(corregidos[k] < nivel)
    return filas
