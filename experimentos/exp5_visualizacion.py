################## Experimento 5: interpolacion de las franjas (visualizacion) ##################
# Los pixeles de las franjas se descartaron, pero en los casos sinteticos se conoce la imagen
# original, asi que se puede medir que tan cerca queda el relleno lineal/bilineal del contenido
# real. Se usa el orden verdadero (para aislar la interpolacion del ensamblaje) y se mide el RMSE
# solo en las franjas INTERNAS (el borde externo es replicacion).
#
# Salidas: resultados/exp5_visualizacion.json, figuras/exp5_visualizacion.png

import time
import numpy as np
from matplotlib import pyplot as plt
from comun import imagenes, cargar, configs_validas, guardar_fig, guardar_json
from mosaico.randomizador import referencia, crop_centrado
from mosaico.geometria import geometria
from mosaico.visualizacion import rellenar_separaciones, mascara_valida_1d

SEMILLA = 5
DS = (1, 3, 5)
rng = np.random.default_rng(SEMILLA)

err = {d: [] for d in DS}
tiem = []
lista = imagenes('prueba')
for nombre, ruta, cara in lista:
    img = cargar(ruta, cara)
    for d in DS:
        cfgs = configs_validas(*img.shape[:2], d)
        if not cfgs:
            continue
        R, C = cfgs[int(rng.integers(len(cfgs)))]
        geo = geometria(*img.shape[:2], R, C, d)
        ref = referencia(img, R, C, d)                      # parches en su lugar, franjas en cero
        verdad, _ = crop_centrado(img, geo['H'], geo['W'])
        vf = mascara_valida_1d(R, geo['s_h'], geo['p_h'], geo['q'])
        vc = mascara_valida_1d(C, geo['s_w'], geo['p_w'], geo['q'])
        franja = ~(vf[:, None] & vc[None, :])
        f_in, c_in = np.where(vf)[0], np.where(vc)[0]
        interior = np.zeros_like(franja)
        interior[f_in[0]:f_in[-1] + 1, c_in[0]:c_in[-1] + 1] = True
        sel = franja & interior
        t0 = time.perf_counter()
        out = rellenar_separaciones(ref, R, C, d)
        tiem.append((time.perf_counter() - t0) / (geo['H'] * geo['W']) * 1e6)
        e = out[sel].astype(float) - verdad[sel]
        err[d].append(float(np.sqrt(np.mean(e ** 2))))

res = {'rmse_franjas_internas': {'lineal': {d: float(np.mean(v)) for d, v in err.items()}},
       'tiempo_s_por_megapixel': float(np.mean(tiem)),
       'n_por_d': {d: len(err[d]) for d in DS}}
print('metodo    ' + '  '.join(f'd={d}' for d in DS) + '   (RMSE en niveles de gris 0-255)')
print('lineal    ' + '  '.join(f'{res["rmse_franjas_internas"]["lineal"][d]:.2f}' for d in DS))
guardar_json(res, 'exp5_visualizacion.json')

# figura: zoom a un cruce de franjas con d = 5
nombre, ruta, cara = lista[0]
img = cargar(ruta, cara)
R, C, d = 5, 7, 5
geo = geometria(*img.shape[:2], R, C, d)
ref = referencia(img, R, C, d)
verdad, _ = crop_centrado(img, geo['H'], geo['W'])
y0, x0 = 2 * geo['s_h'] - 30, 3 * geo['s_w'] - 30
L = 60
fig, ax = plt.subplots(1, 3, figsize=(7.2, 2.6))
paneles = [('franjas en cero', ref), ('lineal + bilineal', rellenar_separaciones(ref, R, C, d)),
           ('original', verdad)]
for a, (tit, im) in zip(ax, paneles):
    a.imshow(im[y0:y0 + L, x0:x0 + L], interpolation='nearest')
    a.set_title(tit, fontsize=9)
    a.axis('off')
plt.subplots_adjust(wspace=0.05, hspace=0.15)
guardar_fig(fig, 'exp5_visualizacion.png')
