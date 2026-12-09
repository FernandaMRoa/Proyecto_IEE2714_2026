################### Experimento 2: medida de compatibilidad entre parches ###################
# Para cada union verdadera i -> j (horizontal o vertical) se revisa si j es la pieza de MENOR
# disimilitud para i (exactitud del mejor vecino). Mide la calidad de la medida por si sola, sin el
# algoritmo de ensamblaje, segun d y el espacio de color:
#   MGC (RGB)          Mahalanobis del gradiente adaptada a la separacion d, en RGB
#   MGC (Lab)          la misma en Lab (medida usada por defecto)
# Se usa el conjunto de PRUEBA (no se ajusto nada con el).
#
# Salidas: resultados/exp2_compatibilidad.json, figuras/exp2_compatibilidad.png

import time
import numpy as np
from matplotlib import pyplot as plt
from comun import imagenes, cargar, configs_validas, guardar_fig, guardar_json
from mosaico.randomizador import generar_caso
from mosaico.interleave import extraer_parches
from mosaico.compatibilidad import disimilitudes

SEMILLA = 1
DS = (0, 1, 3, 5)
rng = np.random.default_rng(SEMILLA)


def med(D):
    return D / np.median(D[np.isfinite(D)])


MEDIDAS = {
    'MGC (RGB)': lambda X, d: disimilitudes(X, d, 'mgc', 'rgb'),
    'MGC (Lab)': lambda X, d: disimilitudes(X, d, 'mgc', 'lab'),
}
ESTILOS = {'MGC (RGB)': dict(color='tab:orange', ls='--', marker='^'),
           'MGC (Lab)': dict(color='k', ls='-', marker='o')}


def exactitud_vecino(Dh, Dv, P):
    R, C = P.shape
    ok = [np.argmin(Dh[P[r, c]]) == P[r, c + 1] for r in range(R) for c in range(C - 1)]
    ok += [np.argmin(Dv[P[r, c]]) == P[r + 1, c] for r in range(R - 1) for c in range(C)]
    return float(np.mean(ok))


res = {m: {d: [] for d in DS} for m in MEDIDAS}
tiempos = {m: [] for m in MEDIDAS}
lista = imagenes('prueba')
for k, (nombre, ruta, cara) in enumerate(lista):
    img = cargar(ruta, cara)
    for d in DS:
        cfgs = configs_validas(*img.shape[:2], d)
        if not cfgs:
            continue
        R, C = cfgs[int(rng.integers(len(cfgs)))]
        m, pub, gt = generar_caso(img, R, C, d, int(rng.integers(1 << 30)))
        P = np.array(gt['P_gt']) - 1
        X, _ = extraer_parches(m, R, C, d)
        for nom, f in MEDIDAS.items():
            t0 = time.perf_counter()
            Dh, Dv = f(X, d)
            tiempos[nom].append(time.perf_counter() - t0)
            res[nom][d].append(exactitud_vecino(Dh, Dv, P))
    if k % 20 == 0:
        print(f'  {k}/{len(lista)}')

resultados = {'exactitud_mejor_vecino': {m: {d: float(np.mean(v)) for d, v in r.items()} for m, r in res.items()},
              'n_casos_por_d': {d: len(res['MGC (Lab)'][d]) for d in DS},
              'tiempo_medio_s': {m: float(np.mean(t)) for m, t in tiempos.items()}}
print('Medida           ' + '  '.join(f'd={d}  ' for d in DS) + ' tiempo')
for m in MEDIDAS:
    e = resultados['exactitud_mejor_vecino'][m]
    print(f'{m:16s} ' + '  '.join(f'{e[d]:.3f}' for d in DS) + f'  {resultados["tiempo_medio_s"][m] * 1000:.1f} ms')
guardar_json(resultados, 'exp2_compatibilidad.json')

fig, ax = plt.subplots(figsize=(5.2, 3.4))
for m in MEDIDAS:
    e = resultados['exactitud_mejor_vecino'][m]
    ax.plot(DS, [100 * e[d] for d in DS], label=m, lw=1.6, ms=5, **ESTILOS[m])
ax.set_xticks(DS)
ax.set_xlabel('interleave d [px]')
ax.set_ylabel('exactitud del mejor vecino [%]')
ax.grid(alpha=0.3)
ax.legend(fontsize=8)
guardar_fig(fig, 'exp2_compatibilidad.png')
