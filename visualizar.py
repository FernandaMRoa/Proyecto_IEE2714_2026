"""Visualizacion continua de una reconstruccion (script de linea de comandos).

Rellena las franjas de separacion de una imagen reconstruida para verla "continua".

Uso:
    python visualizar.py RECONSTRUIDA R C [--d D] [--salida ARCHIVO]

    RECONSTRUIDA   imagen con los parches ordenados y franjas en cero (reconstruida.png)
    R, C           filas y columnas de la grilla
    --d            interleave. Si no se da, se estima igual que en el ensamblador
    --salida       archivo de salida (por defecto visualizacion.png)

Ejemplo:
    python visualizar.py salida/reconstruida.png 5 7 --salida salida/vis.png

Las franjas se rellenan con interpolacion lineal entre los bordes de los parches y bilineal en los
cruces. El borde externo de la imagen se rellena repitiendo el valor del borde.
"""
import argparse
from mosaico.imagenes import leer_rgb, guardar_rgb
from mosaico.interleave import estimar_interleave
from mosaico.visualizacion import rellenar_separaciones


def main():
    ap = argparse.ArgumentParser(description='Interpola las franjas de separacion')
    ap.add_argument('reconstruida')
    ap.add_argument('R', type=int)
    ap.add_argument('C', type=int)
    ap.add_argument('--d', type=int)
    ap.add_argument('--salida', default='visualizacion.png')
    a = ap.parse_args()
    img = leer_rgb(a.reconstruida)
    d = a.d if a.d is not None else estimar_interleave(img, a.R, a.C)[0]
    guardar_rgb(a.salida, rellenar_separaciones(img, a.R, a.C, d))
    print(f'd = {d} -> {a.salida}')


if __name__ == '__main__':
    main()
