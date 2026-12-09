##################### Resumen de los numeros del informe final #####################
# Lee los resultados de los experimentos (carpeta resultados/) e imprime todos los numeros que
# aparecen en el texto, las tablas y las leyendas del informe final.
# Hay que correr antes exp1 a exp6 (y exp4 desarrollo si se quiere comparar con desarrollo).
#
# Uso (desde la raiz del repositorio):  python experimentos/resumen_informe.py

import json
import os
import numpy as np
from comun import CARPETA_RES


def cargar_json(nombre):
    ruta = os.path.join(CARPETA_RES, nombre)
    if not os.path.exists(ruta):
        print(f'  (falta {nombre}: correr el experimento correspondiente)')
        return None
    with open(ruta) as f:
        return json.load(f)


def conjunto(nombre):
    "Conjunto de datos de una imagen segun su nombre"
    if nombre.startswith('cubo'):
        return 'panorama'
    if nombre.startswith('s'):
        return 'Set14'
    if nombre.startswith('u'):
        return 'Urban100'
    return 'BSD100'


# ---------------------------------------------------------------- Parte 1: interleave (exp1)
print('\n=== Interleave (exp1) ===')
r = cargar_json('exp1_interleave.json')
if r:
    for pert, v in r['resumen'].items():
        print(f'  {pert:12s} n={v["n"]:4d}  exactitud={100 * v["exactitud"]:.1f} %')
    t = r['tiempo_estimacion_s']
    print(f'  tiempo medio = {1000 * t["media"]:.0f} ms, maximo = {t["max"]:.2f} s')
    print(f'  no identificable: n={r["no_identificable"]["n"]}, '
          f'devuelve el d mayor en {100 * r["no_identificable"]["frac_estima_d_mayor"]:.0f} %')
    print(f'  JPEG: n={r["jpeg"]["n"]}, exactitud={100 * r["jpeg"]["exactitud"]:.0f} %')

# ---------------------------------------------------------------- Parte 1: visualizacion (exp5)
print('\n=== Visualizacion (exp5): RMSE en franjas internas ===')
r = cargar_json('exp5_visualizacion.json')
if r:
    for met, v in r['rmse_franjas_internas'].items():
        print(f'  {met:9s} ' + '  '.join(f'd={d}: {x:.1f}' for d, x in v.items()))

# ---------------------------------------------------------------- Parte 2: compatibilidad (exp2)
print('\n=== Compatibilidad (exp2): exactitud del mejor vecino [%] ===')
r = cargar_json('exp2_compatibilidad.json')
if r:
    for med, v in r['exactitud_mejor_vecino'].items():
        print(f'  {med:12s} ' + '  '.join(f'd={d}: {100 * x:.1f}' for d, x in v.items())
              + f'   tiempo = {1000 * r["tiempo_medio_s"][med]:.1f} ms')

# ---------------------------------------------------------------- Parte 2: benchmark (exp4)
print('\n=== Benchmark de prueba (exp4): Tabla 1 ===')
r = cargar_json('exp4_benchmark_prueba.json')
if r:
    for modo in ('anclaje', 'sin_anclaje'):
        res = r['resumen'][modo]
        print(f'  -- {modo}')
        for d, v in list(res['por_d'].items()) + [('Total', res['total'])]:
            print(f'    d={d:5s} A_pos={v["A_pos"]:.3f}  A_adj={v["A_adj"]:.3f}  '
                  f'exito={100 * v["perfectas"]:.1f} %  t={v["tiempo_medio"]:.2f} s')
        tot = res['total']
        print(f'    tiempo: p95 = {tot["tiempo_p95"]:.2f} s, maximo = {tot["tiempo_max"]:.2f} s')
        for n_txt, v in res['por_N'].items():
            print(f'    {n_txt:10s} exito={100 * v["perfectas"]:.1f} %  t={v["tiempo_medio"]:.2f} s')

    casos = [c for c in r['casos'] if c['modo'] == 'anclaje']
    print('  -- con anclaje, por conjunto')
    fallas_total = sum(not c['perfecta'] for c in casos)
    for nom in ('BSD100', 'Set14', 'panorama', 'Urban100'):
        cs = [c for c in casos if conjunto(c['imagen']) == nom]
        fallas = sum(not c['perfecta'] for c in cs)
        print(f'    {nom:9s} n={len(cs):3d}  exito={100 * np.mean([c["perfecta"] for c in cs]):.1f} %  '
              f'fallas={fallas} de {fallas_total}')
    print('  -- con anclaje, tiempo medio por etapa [s]')
    for etapa in ('interleave_y_extraccion', 'compatibilidad', 'colocacion', 'refinamiento'):
        print(f'    {etapa:24s} {np.mean([c["tiempos"][etapa] for c in casos]):.3f}')
    pano = [c for c in casos if conjunto(c['imagen']) == 'panorama']
    if pano:
        print(f'    panorama: tiempo maximo = {max(c["tiempo"] for c in pano):.2f} s, '
              f'parche mas grande = {max(max(c["p_h"], c["p_w"]) for c in pano)} px')
    mem = r['resumen'].get('mem_max_MB')
    if mem is None:
        print('  memoria maxima = no medida (en Windows: pip install psutil y volver a correr exp4)')
    else:
        print(f'  memoria maxima = {mem:.0f} MB')

r = cargar_json('exp4_benchmark_desarrollo.json')
if r:
    v = r['resumen']['anclaje']['total']
    print(f'  desarrollo (con anclaje): A_pos={v["A_pos"]:.3f}  exito={100 * v["perfectas"]:.1f} %')

# ---------------------------------------------------------------- Parte 2: ablacion (exp3)
print('\n=== Ablacion (exp3): Tabla 2 ===')
r = cargar_json('exp3_ablacion.json')
if r:
    for var, por_d in r['resumen'].items():
        txt = '  '.join(f'd={d}: A_pos={v["A_pos"]:.3f} exito={100 * v["perfectas"]:.1f} '
                        f'fallas={v["fallas_optimizacion"]}/{v["fallas_energia"]}'
                        for d, v in por_d.items())
        t = np.mean([v['tiempo_medio'] for v in por_d.values()])
        print(f'  {var:18s} {txt}  t={t:.2f} s')

# ---------------------------------------------------------------- Parte 2: figuras (exp6)
print('\n=== Figuras de ejemplo y falla (exp6) ===')
r = cargar_json('exp6_figuras.json')
if r:
    for k in ('ejemplo', 'falla'):
        v = r[k]
        m = v['metricas']
        print(f'  {k:8s} {v["imagen"]} {v["R"]}x{v["C"]} d={v["d"]}  '
              f'A_pos={m["A_pos"]:.2f}  A_adj={m["A_adj"]:.2f}')
