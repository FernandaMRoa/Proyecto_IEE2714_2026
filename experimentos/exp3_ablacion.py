###################### Experimento 3: ablacion del ensamblador ######################
# Contribucion de cada etapa de la estrategia global, sobre casos de PRUEBA con d = 3 y d = 5
# (con d = 0 y 1 casi todas las variantes aciertan y no se distinguen):
#   A. solo colocacion codiciosa desde el anclaje
#   B. A + busqueda local (intercambios y desplazamientos de bloques)
#   C. B + re-ensamblado por segmentos  (= configuracion por defecto)
# y una variante de la configuracion por defecto: normalizacion por la mediana.
# Tambien se cuenta, en las fallas, si la energia de la solucion verdadera es menor que la de la
# encontrada (falla de optimizacion) o no (falla de la medida / energia).
#
# Salidas: resultados/exp3_ablacion.json

import numpy as np
from multiprocessing import Pool
from comun import imagenes, cargar, configs_validas, guardar_json
from mosaico.randomizador import generar_caso
from mosaico.ensamblador import ensamblar, costos, energia, CONFIG_DEFECTO
from mosaico.interleave import extraer_parches
from mosaico.evaluacion import metricas

SEMILLA = 2
VARIANTES = {
    'A_codicioso': {'refinar': False, 'segmentos': False},
    'B_+busqueda_local': {'segmentos': False},
    'C_completo': {},
    'C_norm_mediana': {'normalizacion': 'mediana'},
}


def casos():
    rng = np.random.default_rng(SEMILLA)
    out = []
    for nombre, ruta, cara in imagenes('prueba'):
        for d in (3, 5):
            H0W0 = cargar(ruta, cara).shape[:2]
            cfgs = configs_validas(*H0W0, d)
            if cfgs:
                out.append((nombre, ruta, cara, d, cfgs[int(rng.integers(len(cfgs)))], int(rng.integers(1 << 30))))
    return out


def correr(caso):
    nombre, ruta, cara, d, (R, C), sem = caso
    m, pub, gt = generar_caso(cargar(ruta, cara), R, C, d, sem)
    X, _ = extraer_parches(m, R, C, d)
    P_gt = np.array(gt['P_gt']) - 1
    out = []
    for var, cfg in VARIANTES.items():
        r = ensamblar(m, R, C, pub['anclaje'], cfg)
        mt = metricas(r['P'], gt['P_gt'])
        c = dict(CONFIG_DEFECTO)
        c.update(cfg)
        Dh, Dv = costos(X, d, c)
        tipo = None
        if not mt['perfecta']:
            tipo = 'optimizacion' if energia(P_gt, Dh, Dv) < energia(r['P'] - 1, Dh, Dv) else 'energia'
        out.append({'imagen': nombre, 'd': d, 'R': R, 'C': C, 'variante': var, 'A_pos': mt['A_pos'],
                    'A_adj': mt['A_adj'], 'perfecta': mt['perfecta'], 'tiempo': r['tiempos']['total'],
                    'tipo_falla': tipo})
    return out


if __name__ == '__main__':
    lista = casos()
    with Pool(2) as p:
        filas = [f for r in p.imap_unordered(correr, lista, chunksize=4) for f in r]
    resumen = {}
    print('variante            d   A_pos  A_adj  perfectas  t[s]  fallas(opt/energia)')
    for var in VARIANTES:
        resumen[var] = {}
        for d in (3, 5):
            s = [f for f in filas if f['variante'] == var and f['d'] == d]
            r = {'n': len(s), 'A_pos': float(np.mean([f['A_pos'] for f in s])),
                 'A_adj': float(np.mean([f['A_adj'] for f in s])),
                 'perfectas': float(np.mean([f['perfecta'] for f in s])),
                 'tiempo_medio': float(np.mean([f['tiempo'] for f in s])),
                 'fallas_optimizacion': sum(f['tipo_falla'] == 'optimizacion' for f in s),
                 'fallas_energia': sum(f['tipo_falla'] == 'energia' for f in s)}
            resumen[var][d] = r
            print(f'{var:18s} {d}  {r["A_pos"]:.3f}  {r["A_adj"]:.3f}  {r["perfectas"]:.3f}     '
                  f'{r["tiempo_medio"]:.2f}  {r["fallas_optimizacion"]}/{r["fallas_energia"]}')
    guardar_json({'resumen': resumen, 'casos': filas}, 'exp3_ablacion.json')
