"""Visualizacion continua de la reconstruccion: relleno de las franjas de separacion (seccion 4).

Interpolacion lineal entre los bordes de los parches a ambos lados de cada franja, bilineal en los
cruces (con las 4 esquinas de los parches diagonales) y extension del valor de borde en el marco
externo. Se implementa como una interpolacion separable sobre la grilla de pixeles validos.
"""

import numpy as np
from .geometria import geometria


def mascara_valida_1d(n_celdas, s, p, q):
    "True en los indices (filas o columnas) que pertenecen a un parche"
    m = np.zeros(n_celdas * s, dtype=bool)
    for i in range(n_celdas):
        m[i * s + q: i * s + q + p] = True
    return m


def _vecinos_1d(valido):
    """Para cada indice: indice valido anterior (a), siguiente (b) y peso t en [0, 1] tal que el
    valor interpolado es (1-t) x[a] + t x[b]. En los indices validos a = b = i. Antes del primer
    parche y despues del ultimo se replica el borde (a = b = primer/ultimo valido)."""
    n = len(valido)
    idx = np.arange(n)
    pos = idx[valido]
    j = np.searchsorted(pos, idx, side='right') - 1 # posicion en 'pos' del ultimo valido <= i
    a = pos[np.clip(j, 0, len(pos) - 1)]
    b = pos[np.clip(j + 1, 0, len(pos) - 1)]
    b = np.where(valido, idx, b)
    t = np.where(b > a, (idx - a) / np.maximum(b - a, 1), 0.0)
    return a, b, t


def _lineal(img, vf, vc):
    "Interpolacion separable: lineal en franjas, bilineal en cruces, replicacion afuera"
    af, bf, tf = _vecinos_1d(vf)
    ac, bc, tc = _vecinos_1d(vc)
    x = img.astype(np.float64)
    tf, tc = tf[:, None, None], tc[None, :, None]
    return ((1 - tf) * (1 - tc) * x[af][:, ac] + (1 - tf) * tc * x[af][:, bc] +
            tf * (1 - tc) * x[bf][:, ac] + tf * tc * x[bf][:, bc])


def rellenar_separaciones(imagen, R, C, d):
    """Devuelve una imagen uint8 del mismo tamaño que 'imagen' con las franjas de separacion
    rellenadas. 'imagen' es la reconstruccion (parches en su lugar y ceros en las franjas)."""
    H, W = imagen.shape[:2]
    if d == 0:
        return imagen.copy()
    geo = geometria(H, W, R, C, d, estricto=False)
    vf = mascara_valida_1d(R, geo['s_h'], geo['p_h'], geo['q'])
    vc = mascara_valida_1d(C, geo['s_w'], geo['p_w'], geo['q'])
    vf = np.concatenate([vf, np.zeros(H - vf.size, dtype=bool)])
    vc = np.concatenate([vc, np.zeros(W - vc.size, dtype=bool)])
    out = _lineal(imagen, vf, vc)
    return np.clip(np.round(out), 0, 255).astype(np.uint8)
