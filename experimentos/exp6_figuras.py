################ Experimento 6: figuras de ejemplo para el informe ################
# (a) Ejemplo completo: mosaico de entrada -> reconstruccion -> visualizacion continua.
# (b) Caso de falla tipico del benchmark de prueba (requiere haber corrido exp4_benchmark.py):
#     se marcan en rojo las celdas con la pieza equivocada.
#
# Salidas: figuras/exp6_ejemplo.png, figuras/exp6_falla.png, resultados/exp6_figuras.json

import json
import os
import numpy as np
from matplotlib import pyplot as plt
from matplotlib.patches import Rectangle
from comun import imagenes, cargar, guardar_fig, guardar_json, CARPETA_RES
from mosaico.randomizador import generar_caso, referencia
from mosaico.ensamblador import ensamblar
from mosaico.evaluacion import metricas
from mosaico.visualizacion import rellenar_separaciones

resultados = {}


def marcar(a, r, c, geo, color, lw=2.0):
    a.add_patch(Rectangle((c * geo['s_w'], r * geo['s_h']), geo['s_w'], geo['s_h'],
                          fill=False, ec=color, lw=lw))


# (a) ejemplo completo
ruta = [r for n, r, _ in imagenes('prueba') if n == 'u068'][0]
img = cargar(ruta)
R, C, d, sem = 6, 8, 3, 7
m, pub, gt = generar_caso(img, R, C, d, sem)
res = ensamblar(m, R, C, pub['anclaje'])
mt = metricas(res['P'], gt['P_gt'])
vis = rellenar_separaciones(res['imagen'], R, C, res['d'])
geo = res['diagnostico']['geometria']
rs, cs, rt, ct = pub['anclaje']
resultados['ejemplo'] = {'imagen': 'u068', 'R': R, 'C': C, 'd': d, 'd_est': res['d'], 'anclaje': pub['anclaje'],
                         'metricas': mt, 'tiempos': res['tiempos']}
print('Ejemplo:', mt, {k: round(v, 3) for k, v in res['tiempos'].items()})

fig, ax = plt.subplots(1, 3, figsize=(14, 3.6))
ax[0].imshow(m)
marcar(ax[0], rs - 1, cs - 1, geo, 'red')
ax[0].set_title(f'(a) entrada: {R}x{C}, d = {d} (anclaje en rojo)', fontsize=10)
ax[1].imshow(res['imagen'])
marcar(ax[1], rt - 1, ct - 1, geo, 'red')
ax[1].set_title(f'(b) reconstruccion: d estimado = {res["d"]}, A_pos = {mt["A_pos"]:.2f}', fontsize=10)
ax[2].imshow(vis)
ax[2].set_title('(c) visualizacion (franjas interpoladas)', fontsize=10)
for a in ax:
    a.axis('off')
plt.subplots_adjust(wspace=0.03)
guardar_fig(fig, 'exp6_ejemplo.png')


# (b) caso de falla del benchmark de prueba
ruta_b = os.path.join(CARPETA_RES, 'exp4_benchmark_prueba.json')
if os.path.exists(ruta_b):
    with open(ruta_b) as f:
        casos = json.load(f)['casos']
    fallas = [c for c in casos if c['modo'] == 'anclaje' and not c['perfecta']]
    # la falla donde mas se nota la diferencia entre A_adj y A_pos (bloques correctos desplazados)
    c = max(fallas, key=lambda c: c['A_adj'] - c['A_pos'])
    import exp4_benchmark as e4                     # se regenera exactamente el mismo caso
    caso = [k for k in e4.casos() if k[0] == c['imagen'] and k[3] == c['d']][0]
    nombre, ruta, cara, d, (R, C), sem = caso
    img = cargar(ruta, cara)
    m, pub, gt = generar_caso(img, R, C, d, sem)
    res = ensamblar(m, R, C, pub['anclaje'])
    mt = metricas(res['P'], gt['P_gt'])
    geo = res['diagnostico']['geometria']
    ref = referencia(img, R, C, d)
    resultados['falla'] = {'imagen': nombre, 'R': R, 'C': C, 'd': d, 'metricas': mt}
    print('Falla:', nombre, R, C, d, mt)
    fig, ax = plt.subplots(1, 2, figsize=(6.4, 4.9))
    ax[0].imshow(ref)
    ax[0].set_title(f'orden verdadero ({nombre}, {R}x{C}, d = {d})', fontsize=9)
    ax[1].imshow(res['imagen'])
    Pe, Pg = res['P'], np.array(gt['P_gt'])
    for r in range(R):
        for cc in range(C):
            if Pe[r, cc] != Pg[r, cc]:
                marcar(ax[1], r, cc, geo, 'red', 1.2)
    ax[1].set_title(f'reconstruccion: A_pos = {mt["A_pos"]:.2f}, A_adj = {mt["A_adj"]:.2f}', fontsize=9)
    for a in ax:
        a.axis('off')
    plt.subplots_adjust(wspace=0.04)
    guardar_fig(fig, 'exp6_falla.png')

guardar_json(resultados, 'exp6_figuras.json')
