####################### Experimento 1: estimacion del interleave #######################
# Exactitud de la estimacion automatica de d en casos normales y con contenido negro adversarial
# (lineas, bloques, marco, mitad negra, imagen casi negra).
#
# Ademas se construye el caso NO IDENTIFICABLE: si TODAS las piezas tienen su primera y ultima
# fila/columna exactamente en cero, el mosaico es identico (pixel a pixel) al de un d mayor, y
# ningun metodo puede distinguirlos.
#
# Salidas: resultados/exp1_interleave.json, figuras/exp1_ejemplo_adversarial.png

import time
import numpy as np
from matplotlib import pyplot as plt
from comun import imagenes, cargar, configs_validas, guardar_fig, guardar_json
from mosaico.randomizador import generar_caso, crop_centrado
from mosaico.interleave import estimar_interleave
from mosaico.geometria import geometria

SEMILLA = 0
CANDIDATOS = (0, 1, 3, 5)
rng = np.random.default_rng(SEMILLA)
resultados = {}


# 1. Perturbaciones de contenido negro (se aplican a la imagen ORIGINAL antes de desordenar)

def lineas(img):
    x = img.copy()
    H, W = x.shape[:2]
    for _ in range(12):
        a = int(rng.integers(1, 4))
        f = int(rng.integers(0, H - a))
        x[f:f + a] = 0
        c = int(rng.integers(0, W - a))
        x[:, c:c + a] = 0
    return x


def bloques(img):
    x = img.copy()
    H, W = x.shape[:2]
    for _ in range(8):
        h, w = int(rng.integers(H // 20, H // 3)), int(rng.integers(W // 20, W // 3))
        f, c = int(rng.integers(0, H - h)), int(rng.integers(0, W - w))
        x[f:f + h, c:c + w] = 0
    return x


def marco(img):
    x = img.copy()
    x[:12], x[-12:], x[:, :12], x[:, -12:] = 0, 0, 0, 0
    return x


def mitad_negra(img):
    x = img.copy()
    x[x.shape[0] // 2:] = 0
    return x


def casi_negra(img):
    "Solo se conserva un circulo central de radio 20 % del lado menor (~10 % del area)"
    H, W = img.shape[:2]
    yy, xx = np.mgrid[:H, :W]
    x = img.copy()
    x[(yy - H / 2) ** 2 + (xx - W / 2) ** 2 > (0.2 * min(H, W)) ** 2] = 0
    return x


PERTURBACIONES = {'ninguna': lambda x: x, 'lineas': lineas, 'bloques': bloques, 'marco': marco,
                  'mitad_negra': mitad_negra, 'casi_negra': casi_negra}


# 2. Barrido: todas las imagenes de desarrollo y prueba, cada d, una grilla valida al azar

lista = imagenes('desarrollo') + imagenes('prueba')
filas = []
t_est = []
ejemplo = None
for k, (nombre, ruta, cara) in enumerate(lista):
    img0 = cargar(ruta, cara)
    for pert, fn in PERTURBACIONES.items():
        if pert != 'ninguna' and k % 2:          # perturbaciones en la mitad de las imagenes
            continue
        img = fn(img0)
        for d in CANDIDATOS:
            cfgs = configs_validas(*img.shape[:2], d)
            if not cfgs:
                continue
            R, C = cfgs[int(rng.integers(len(cfgs)))]
            m, pub, gt = generar_caso(img, R, C, d, int(rng.integers(1 << 30)))
            t0 = time.perf_counter()
            d_est, diag = estimar_interleave(m, R, C)
            t_est.append(time.perf_counter() - t0)
            filas.append({'imagen': nombre, 'perturbacion': pert, 'R': R, 'C': C, 'd': d,
                          'd_est': d_est, 'modo': diag['modo'],
                          'margen': diag['margen_siguiente'],
                          'frac_negro': diag['fraccion_contenido_negro'], 'pixeles': m.shape[0] * m.shape[1]})
            if pert == 'bloques' and d == 3 and ejemplo is None:
                ejemplo = (m, R, C, d, d_est)
    if k % 40 == 0:
        print(f'  {k}/{len(lista)} imagenes')

resumen = {}
for pert in PERTURBACIONES:
    sub = [f for f in filas if f['perturbacion'] == pert]
    resumen[pert] = {'n': len(sub),
                     'exactitud': float(np.mean([f['d_est'] == f['d'] for f in sub])),
                     'por_d': {d: float(np.mean([f['d_est'] == f['d'] for f in sub if f['d'] == d]))
                               for d in CANDIDATOS}}
    print(f'{pert:12s} n={len(sub):4d}  exactitud={resumen[pert]["exactitud"]:.3f}')
resultados['resumen'] = resumen
resultados['tiempo_estimacion_s'] = {'media': float(np.mean(t_est)), 'max': float(np.max(t_est))}
resultados['casos'] = filas
fallas = [f for f in filas if f['d_est'] != f['d']]
resultados['fallas'] = fallas
print(f'Fallas del estimador: {len(fallas)} de {len(filas)}')


# 3. Caso no identificable: primera y ultima fila/columna de contenido de TODAS las piezas en cero

no_ident = []
for nombre, ruta, cara in imagenes('prueba')[:20]:
    img0 = cargar(ruta, cara)
    for d in (0, 1, 3):
        cfgs = configs_validas(*img0.shape[:2], d)
        R, C = cfgs[0]
        geo = geometria(*img0.shape[:2], R, C, d)
        img, _ = crop_centrado(img0, geo['H'], geo['W'])
        img = img.copy()
        q, sh, sw, ph, pw = geo['q'], geo['s_h'], geo['s_w'], geo['p_h'], geo['p_w']
        for i in range(R):
            img[i * sh + q] = 0
            img[i * sh + q + ph - 1] = 0
        for j in range(C):
            img[:, j * sw + q] = 0
            img[:, j * sw + q + pw - 1] = 0
        m, pub, gt = generar_caso(img, R, C, d, 1)
        no_ident.append({'d': d, 'd_est': estimar_interleave(m, R, C)[0]})
resultados['no_identificable'] = {
    'n': len(no_ident), 'frac_estima_d_mayor': float(np.mean([c['d_est'] > c['d'] for c in no_ident])),
    'casos': no_ident}
print('No identificable: fraccion que estima un d mayor =', resultados['no_identificable']['frac_estima_d_mayor'])
# 3b. Mosaicos guardados con compresion con perdidas (JPEG): las franjas dejan de ser cero
#     exacto y se activa el modo tolerante del estimador.
import io as _io
import imageio.v3 as iio
jpeg = []
for k, (nombre, ruta, cara) in enumerate([x for x in imagenes('prueba') if x[0][0] in 'ub'][::3][:30]):
    img0 = cargar(ruta, cara)
    for d in CANDIDATOS:
        cfgs = configs_validas(*img0.shape[:2], d)
        if not cfgs:
            continue
        R, C = cfgs[0]
        m, pub, gt = generar_caso(img0, R, C, d, k)
        for calidad in (75, 90):
            buf = _io.BytesIO()
            iio.imwrite(buf, m, extension='.jpg', quality=calidad)
            mj = iio.imread(buf.getvalue(), extension='.jpg')
            d_est, diag = estimar_interleave(mj, R, C)
            jpeg.append({'imagen': nombre, 'd': d, 'calidad': calidad, 'd_est': d_est, 'modo': diag['modo']})
resultados['jpeg'] = {'n': len(jpeg), 'exactitud': float(np.mean([c['d_est'] == c['d'] for c in jpeg])),
                      'casos': jpeg}
print(f'JPEG: {len(jpeg)} casos, exactitud = {resultados["jpeg"]["exactitud"]:.3f}')
guardar_json(resultados, 'exp1_interleave.json')


# 4. Figura: ejemplo de mosaico con bloques negros y perfil de filas en cero por posicion local

if ejemplo is not None:
    m, R, C, d, d_est = ejemplo
    s_h = m.shape[0] // R
    filas_cero = ~(m.max(axis=2) > 0).reshape(R, s_h, -1).any(axis=2)
    fig, ax = plt.subplots(1, 2, figsize=(11, 4), gridspec_kw={'width_ratios': [1.3, 1]})
    ax[0].imshow(m)
    ax[0].set_title(f'Mosaico {R}x{C}, d={d} con bloques negros', fontsize=9)
    ax[0].axis('off')
    ax[1].plot(np.arange(s_h), filas_cero.mean(axis=0), 'k-', lw=1.5, label='fraccion de celdas con fila en cero')
    ax[1].set_xlabel('fila local dentro de la celda')
    ax[1].set_ylabel('fraccion de celdas')
    ax[1].set_title(f'd estimado = {d_est}', fontsize=9)
    ax[1].legend(fontsize=8)
    ax[1].grid(alpha=0.3)
    guardar_fig(fig, 'exp1_ejemplo_adversarial.png')
