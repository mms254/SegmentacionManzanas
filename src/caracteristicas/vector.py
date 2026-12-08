"""Vector de características por píxel para los modelos supervisados (M3, M5–M7).

Para cada píxel de una `ImagenProcesada` se calculan hasta 8 características:

- los 3 canales de color de `imagen.color` (RGB en P0, Lab en P7), porque la
  crominancia es lo que separa la manzana del fondo (EDA, sección 5);
- el gris del preprocesado (`imagen.gris`: estándar en P0, de manzana en P7);
- el gris medio en una ventana, como contexto: una manzana es una mancha, no
  un píxel suelto;
- con `usar_textura`, tres medidas de textura del gris estándar: la
  desviación local (variabilidad de intensidad), la magnitud de Sobel
  promediada (bordes) y P(manzana | código LBP), la textura que mejor
  separa el fondo que el color confunde (EDA, sección 7).

`ExtractorCaracteristicas.ajustar` aprende la retroproyección LBP y la media y
la desviación de cada característica, para estandarizarlas: KNN y SVM usan
distancias, y sin estandarizar dominaría la característica de mayor rango.

`muestrear_pixeles` elige los píxeles de entrenamiento: el mismo número de cada
imagen y la mitad de cada clase, para que ni las imágenes con muchas manzanas
ni el fondo (≈ 96 % de los píxeles) dominen el entrenamiento.
"""

import numpy as np

from src.caracteristicas.textura import RetroproyeccionLBP, desviacion_local, magnitud_sobel, media_local
from src.preprocesado.color import gris_estandar

PARAMS_POR_DEFECTO = {
    "ventana_contexto": 7,      # diámetro de una manzana a escala 0,5
    "ventana_desviacion": 5,
    "ventana_sobel": 3,
    "ventana_lbp": 9,
    "usar_textura": True,
}

RANGOS = {
    "ventana_contexto": ("int", 3, 11, 2),
    "ventana_desviacion": ("int", 3, 7, 2),
    "ventana_sobel": ("int", 3, 7, 2),
    "ventana_lbp": ("int", 5, 15, 2),
    "usar_textura": ("cat", (True, False)),
}


class ExtractorCaracteristicas:
    # Calcula el vector de características de cada píxel.

    def __init__(self, params=None):
        self.params = dict(PARAMS_POR_DEFECTO)
        if params is not None:
            for clave, valor in params.items():
                if clave not in PARAMS_POR_DEFECTO:
                    raise KeyError(f"Parámetro de características desconocido: {clave}")
                self.params[clave] = valor
        self.retro_lbp = None
        self.media = None
        self.desviacion = None

    def nombres(self):
        # Nombres de las características en el mismo orden que las columnas del vector.
        nombres = ["color_1", "color_2", "color_3", "gris", "gris_medio_local"]
        if self.params["usar_textura"]:
            nombres.extend(["desviacion_local", "sobel", "lbp_retroproyectado"])
        return nombres

    def calcular(self, imagen):
        # Características sin estandarizar, H×W×F float32.
        mapas = []
        for canal in range(3):
            mapas.append(imagen.color[:, :, canal].astype(np.float32))
        mapas.append(imagen.gris.astype(np.float32))
        mapas.append(media_local(imagen.gris, int(self.params["ventana_contexto"])).astype(np.float32))
        if self.params["usar_textura"]:
            gris = gris_estandar(imagen.rgb)
            mapas.append(desviacion_local(gris, int(self.params["ventana_desviacion"])).astype(np.float32))
            sobel = media_local(magnitud_sobel(gris), int(self.params["ventana_sobel"]))
            mapas.append(sobel.astype(np.float32))
            if self.retro_lbp is None:
                raise RuntimeError("Llama a ajustar() antes de calcular la textura LBP.")
            mapas.append(self.retro_lbp.transform(gris).astype(np.float32))
        return np.stack(mapas, axis=-1)

    def ajustar(self, imagenes, mascaras, indices_muestra):
        """Aprende con las imágenes de train y devuelve sus datos de entrenamiento (x, y).

        La media y la desviación se calculan con los píxeles muestreados
        (`indices_muestra`, de `muestrear_pixeles`), que son los mismos con los
        que se entrena el modelo. x es N×F float32 ya estandarizada; y vale 1
        para manzana y 0 para fondo.
        """
        if self.params["usar_textura"]:
            grises = []
            for imagen in imagenes:
                grises.append(gris_estandar(imagen.rgb))
            self.retro_lbp = RetroproyeccionLBP(int(self.params["ventana_lbp"]))
            self.retro_lbp.fit(grises, mascaras)
        filas_x = []
        filas_y = []
        for imagen, mascara, indices in zip(imagenes, mascaras, indices_muestra):
            caracteristicas = self.calcular(imagen)
            # Los índices se refieren a los mapas aplanados por píxel.
            filas_x.append(caracteristicas.reshape(-1, caracteristicas.shape[-1])[indices])
            filas_y.append(np.asarray(mascara, dtype=bool).ravel()[indices].astype(np.int32))
        x = np.concatenate(filas_x)
        self.media = x.mean(axis=0)
        self.desviacion = x.std(axis=0)
        # Una característica constante no debe provocar una división por cero.
        self.desviacion[self.desviacion == 0] = 1.0
        x = ((x - self.media) / self.desviacion).astype(np.float32)
        return x, np.concatenate(filas_y)

    def transform(self, imagen):
        """Características estandarizadas de todos los píxeles, (H·W)×F float32."""
        if self.media is None:
            raise RuntimeError("Llama a ajustar() antes de transform().")
        caracteristicas = self.calcular(imagen)
        filas = caracteristicas.reshape(-1, caracteristicas.shape[-1])
        return ((filas - self.media) / self.desviacion).astype(np.float32)


def muestrear_pixeles(mascaras, por_clase_y_imagen, generador):
    """Índices (en la imagen aplanada) de los píxeles de entrenamiento de cada imagen.

    De cada imagen se toman hasta `por_clase_y_imagen` píxeles de manzana y el
    mismo número de fondo. Si una imagen tiene menos píxeles de manzana, se
    toman todos.
    """
    indices_por_imagen = []
    for mascara in mascaras:
        plana = np.asarray(mascara, dtype=bool).ravel()
        manzana = np.flatnonzero(plana)
        fondo = np.flatnonzero(~plana)
        if len(manzana) > por_clase_y_imagen:
            manzana = generador.choice(manzana, por_clase_y_imagen, replace=False)
        if len(fondo) > por_clase_y_imagen:
            fondo = generador.choice(fondo, por_clase_y_imagen, replace=False)
        indices_por_imagen.append(np.concatenate([manzana, fondo]))
    return indices_por_imagen
