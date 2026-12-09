"""Descarga las imagenes usadas en los experimentos (no se suben al repositorio por tamaño).

    python datos/descargar_datos.py

Conjuntos (imagenes RGB de 8 bits de uso comun en procesamiento de imagenes):
  - Urban100 (Huang et al., CVPR 2015): 100 fotos urbanas, ~1024 px, muy repetitivas (fachadas,
    ventanas): caso dificil para el ensamblado.
  - BSD100 (Martin et al., ICCV 2001): 100 fotos naturales de 481x321.
  - Set14 (Zeyde et al., 2010): 14 imagenes variadas (algunas en gris).
  - meadow_cube (imageio): panorama cubico, se usan sus 6 caras de 2048x2048 para parches grandes.
Se descargan desde copias publicas en GitHub. Particion: las imagenes con indice <= 50 de
Urban100 y BSD100 son de DESARROLLO (se usaron para elegir la configuracion por defecto) y el resto
son de PRUEBA (solo se usan en el benchmark final).
"""

import os
import urllib.request
from concurrent.futures import ThreadPoolExecutor

AQUI = os.path.dirname(os.path.abspath(__file__))
BASE = 'https://raw.githubusercontent.com/jbhuang0604/SelfExSR/master/data'
IMAGEIO = 'https://raw.githubusercontent.com/imageio/imageio-binaries/master/images'


def lista():
    tareas = []
    for i in range(1, 101):
        tareas.append((f'{BASE}/Urban100/image_SRF_4/img_{i:03d}_SRF_4_HR.png',
                       os.path.join(AQUI, 'urban100', f'u{i:03d}.png')))
        tareas.append((f'{BASE}/BSD100/image_SRF_2/img_{i:03d}_SRF_2_HR.png',
                       os.path.join(AQUI, 'bsd100', f'b{i:03d}.png')))
    for i in range(1, 15):
        tareas.append((f'{BASE}/Set14/image_SRF_2/img_{i:03d}_SRF_2_HR.png',
                       os.path.join(AQUI, 'set14', f's{i:02d}.png')))
    tareas.append((f'{IMAGEIO}/meadow_cube.jpg', os.path.join(AQUI, 'otros', 'meadow_cube.jpg')))
    return tareas


def bajar(t):
    url, destino = t
    if os.path.exists(destino):
        return 'ya existe'
    os.makedirs(os.path.dirname(destino), exist_ok=True)
    urllib.request.urlretrieve(url, destino)
    return 'ok'


if __name__ == '__main__':
    tareas = lista()
    with ThreadPoolExecutor(8) as ex:
        res = list(ex.map(bajar, tareas))
    print(f'{res.count("ok")} descargadas, {res.count("ya existe")} ya existian (total {len(tareas)})')
