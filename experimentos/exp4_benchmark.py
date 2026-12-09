######################### Experimento 4: benchmark completo #########################
# Simula el benchmark oculto: imagenes de PRUEBA nunca usadas para ajustar, grillas R x C al azar
# entre las validas (4..9, parches de 64 a 512 px), d en {0, 1, 3, 5}, permutacion y anclaje al
# azar. Se ejecuta el ensamblador con la configuracion por defecto entregando SOLO el mosaico, R, C
# y el anclaje (el d se estima). Luego se evalua con el ground truth.
# Tambien se ejecuta el modo sin anclaje (bonus) sobre los mismos casos.
#
#   python exp4_benchmark.py            (conjunto de prueba)
#   python exp4_benchmark.py desarrollo (conjunto de desarrollo, el que se uso para ajustar)
#
# Salidas: resultados/exp4_benchmark_<conjunto>.json, figuras/exp4_*.png

import sys
import time
import numpy as np
from multiprocessing import Pool
from matplotlib import pyplot as plt
from comun import imagenes, cargar, configs_validas, guardar_fig, guardar_json
from mosaico.randomizador import generar_caso
from mosaico.ensamblador import ensamblar
from mosaico.evaluacion import metricas

CONJUNTO = sys.argv[1] if len(sys.argv) > 1 else 'prueba'
SEMILLA = 3 if CONJUNTO == 'prueba' else 13
DS = (0, 1, 3, 5)
CASOS_POR_IMAGEN_Y_D = 1
MODOS = ('anclaje', 'sin_anclaje')


def casos():
    rng = np.random.default_rng(SEMILLA)
    out = []
    for nombre, ruta, cara in imagenes(CONJUNTO):
        forma = cargar(ruta, cara).shape[:2]
        for d in DS:
            cfgs = configs_validas(*forma, d)
            for _ in range(CASOS_POR_IMAGEN_Y_D if cfgs else 0):
                out.append((nombre, ruta, cara, d, cfgs[int(rng.integers(len(cfgs)))], int(rng.integers(1 << 30))))
    return out


def memoria_max_MB():
    """Memoria maxima usada por este proceso, en MB.
    'resource' solo existe en Linux y Mac. En Windows se usa psutil si esta instalado
    (pip install psutil); si no, la memoria no se mide y queda en None."""
    try:
        import resource
        kb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        return kb / 2**20 if sys.platform == 'darwin' else kb / 1024   # en Mac viene en bytes
    except ImportError:
        pass
    try:
        import psutil
        return psutil.Process().memory_info().peak_wset / 2**20         # peak_wset: solo Windows
    except (ImportError, AttributeError):
        return None


def correr(caso):
    nombre, ruta, cara, d, (R, C), sem = caso
    m, pub, gt = generar_caso(cargar(ruta, cara), R, C, d, sem)
    out = []
    for modo in MODOS:
        anc = pub['anclaje'] if modo == 'anclaje' else None
        t0 = time.perf_counter()
        r = ensamblar(m, R, C, anc)               # solo mosaico, R, C y anclaje
        t = time.perf_counter() - t0
        mt = metricas(r['P'], gt['P_gt'])
        out.append({'imagen': nombre, 'modo': modo, 'R': R, 'C': C, 'N': R * C, 'd': d,
                    'd_est': r['d'], 'p_h': r['diagnostico']['geometria']['p_h'],
                    'p_w': r['diagnostico']['geometria']['p_w'], 'A_pos': mt['A_pos'], 'A_adj': mt['A_adj'],
                    'perfecta': mt['perfecta'], 'tiempo': t, 'tiempos': r['tiempos'],
                    'solucion': r['diagnostico']['solucion_elegida'],
                    'mem_max_MB': memoria_max_MB()})
    return out


def resumir(filas):
    return {'n': len(filas), 'A_pos': float(np.mean([f['A_pos'] for f in filas])),
            'A_adj': float(np.mean([f['A_adj'] for f in filas])),
            'perfectas': float(np.mean([f['perfecta'] for f in filas])),
            'd_correcto': float(np.mean([f['d_est'] == f['d'] for f in filas])),
            'tiempo_medio': float(np.mean([f['tiempo'] for f in filas])),
            'tiempo_p95': float(np.percentile([f['tiempo'] for f in filas], 95)),
            'tiempo_max': float(np.max([f['tiempo'] for f in filas]))}


if __name__ == '__main__':
    lista = casos()
    print(f'{len(lista)} casos ({CONJUNTO})')
    t0 = time.time()
    with Pool(2) as p:
        filas = []
        for i, r in enumerate(p.imap_unordered(correr, lista, chunksize=2)):
            filas += r
            if i % 50 == 0:
                print(f'  {i}/{len(lista)}  {time.time() - t0:.0f} s')

    resumen = {}
    for modo in MODOS:
        fm = [f for f in filas if f['modo'] == modo]
        resumen[modo] = {'total': resumir(fm), 'por_d': {d: resumir([f for f in fm if f['d'] == d]) for d in DS}}
        grupos = {'N<=25': lambda f: f['N'] <= 25, '25<N<=49': lambda f: 25 < f['N'] <= 49,
                  'N>49': lambda f: f['N'] > 49}
        resumen[modo]['por_N'] = {g: resumir([f for f in fm if fn(f)]) for g, fn in grupos.items()
                                  if any(fn(f) for f in fm)}
        print(f'== {modo}')
        for d in DS:
            r = resumen[modo]['por_d'][d]
            print(f'  d={d}: n={r["n"]} A_pos={r["A_pos"]:.3f} A_adj={r["A_adj"]:.3f} perfectas={r["perfectas"]:.3f} '
                  f'd_ok={r["d_correcto"]:.3f} t={r["tiempo_medio"]:.2f}s (p95 {r["tiempo_p95"]:.2f})')
        r = resumen[modo]['total']
        print(f'  TOTAL: A_pos={r["A_pos"]:.3f} A_adj={r["A_adj"]:.3f} perfectas={r["perfectas"]:.3f} t={r["tiempo_medio"]:.2f}s')
        for g, r in resumen[modo]['por_N'].items():
            print(f'  {g}: n={r["n"]} A_pos={r["A_pos"]:.3f} perfectas={r["perfectas"]:.3f} t={r["tiempo_medio"]:.2f}s')
    mems = [f['mem_max_MB'] for f in filas if f['mem_max_MB'] is not None]
    resumen['mem_max_MB'] = float(max(mems)) if mems else None
    guardar_json({'resumen': resumen, 'casos': filas}, f'exp4_benchmark_{CONJUNTO}.json')

    if CONJUNTO == 'prueba':
        # tiempo vs numero de piezas
        fig, ax = plt.subplots(figsize=(5.2, 3.2))
        for modo, est in (('anclaje', dict(color='k', marker='o', ls='')),
                          ('sin_anclaje', dict(color='tab:orange', marker='^', ls='', mfc='none'))):
            fm = [f for f in filas if f['modo'] == modo]
            ax.plot([f['N'] + (0.4 if modo != 'anclaje' else 0) for f in fm], [f['tiempo'] for f in fm],
                    ms=3.5, alpha=0.6, label=modo.replace('_', ' '), **est)
        ax.set_xlabel('numero de piezas R·C')
        ax.set_ylabel('tiempo total [s]')
        ax.set_yscale('log')
        ax.grid(alpha=0.3)
        ax.legend(fontsize=8)
        guardar_fig(fig, 'exp4_tiempos.png')
