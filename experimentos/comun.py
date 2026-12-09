"""Utilidades compartidas por los scripts de experimentos: rutas, particion desarrollo/prueba,
muestreo de configuraciones validas y guardado de figuras/resultados."""

import glob
import json
import os
import sys

RAIZ = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, RAIZ)
from mosaico.geometria import geometria          # noqa: E402
from mosaico.imagenes import leer_rgb            # noqa: E402

DATOS = os.path.join(RAIZ, 'datos')
CARPETA_FIG = os.path.join(RAIZ, 'figuras')
CARPETA_RES = os.path.join(RAIZ, 'resultados')
os.makedirs(CARPETA_FIG, exist_ok=True)
os.makedirs(CARPETA_RES, exist_ok=True)
MOSTRAR = False


def imagenes(conjunto):
    """'desarrollo': Urban100 y BSD100 con indice <= 50 (usadas para elegir la configuracion).
    'prueba': Urban100 y BSD100 con indice > 50, Set14 y las 6 caras de meadow_cube (nunca se
    usaron para ajustar nada). Devuelve lista de (nombre, ruta, cara) con cara=None salvo cubo."""
    u = sorted(glob.glob(os.path.join(DATOS, 'urban100', '*.png')))
    b = sorted(glob.glob(os.path.join(DATOS, 'bsd100', '*.png')))
    if not u or not b:
        sys.exit('Faltan imagenes: ejecutar primero  python datos/descargar_datos.py')
    if conjunto == 'desarrollo':
        rutas = u[:50] + b[:50]
        return [(os.path.basename(r)[:-4], r, None) for r in rutas]
    rutas = u[50:] + b[50:] + sorted(glob.glob(os.path.join(DATOS, 'set14', '*.png')))
    lst = [(os.path.basename(r)[:-4], r, None) for r in rutas]
    cubo = os.path.join(DATOS, 'otros', 'meadow_cube.jpg')
    if os.path.exists(cubo):
        lst += [(f'cubo{k}', cubo, k) for k in range(6)]
    return lst


def cargar(ruta, cara=None):
    img = leer_rgb(ruta)
    if cara is not None:                     # meadow_cube: 6 caras apiladas verticalmente
        lado = img.shape[1]
        img = img[cara * lado:(cara + 1) * lado]
    return img


def configs_validas(H0, W0, d):
    "Todas las grillas (R, C) oficiales que son validas para una imagen y un d"
    out = []
    for R in range(4, 10):
        for C in range(4, 10):
            try:
                geometria(H0, W0, R, C, d)
                out.append((R, C))
            except ValueError:
                pass
    return out


def guardar_fig(fig, nombre):
    import matplotlib.pyplot as plt
    ruta = os.path.join(CARPETA_FIG, nombre)
    fig.savefig(ruta, dpi=200, bbox_inches='tight')
    if MOSTRAR:
        plt.show()
    plt.close(fig)
    print('  figura guardada ->', ruta)


def guardar_json(datos, nombre):
    ruta = os.path.join(CARPETA_RES, nombre)
    with open(ruta, 'w') as f:
        json.dump(datos, f, indent=2, default=lambda o: o.item() if hasattr(o, 'item') else str(o))
    print('  resultados guardados ->', ruta)
