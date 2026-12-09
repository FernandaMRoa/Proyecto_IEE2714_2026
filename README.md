# Proyecto IEE2714 (2° 2026) — Reconstrucción automática de mosaicos de parches


Integrantes: María Fernanda Muñoz Roa

Programa en Python que reconstruye automáticamente una imagen RGB que fue cortada en una grilla
de R×C piezas, desordenada y con franjas negras entre las piezas, de ancho d ∈ {0, 1, 3, 5}
desconocido. Para reconstruirla solo necesita la imagen desordenada, R, C y un anclaje (la
posición correcta de una pieza). El ancho d se estima solo y no hay parámetros que ajustar para
cada imagen.

---

## 1. Instalación y prueba rápida

Requiere Python ≥ 3.10.

```bash
git clone https://github.com/FernandaMRoa/Proyecto_IEE2714_2026.git
cd Proyecto_IEE2714_2026
pip install -r requirements.txt
python demo.py
```

`demo.py` desordena `imagenes/coffee.png`, la reconstruye y la evalúa. Si todo está bien, al
final aparece `"A_pos": 1.0`.

Dependencias: `numpy`, `scipy`, `scikit-image` y `matplotlib`. No se usa machine learning,
descriptores externos ni solvers externos de ensamblaje u optimización: el descriptor, la
función de compatibilidad y el algoritmo de ensamblaje están implementados en `mosaico/`.

**Todos los comandos se ejecutan desde la carpeta raíz del repositorio.**

---

## 2. Estructura

```
├── ensamblar.py          punto de entrada pincipal: reconstruye un mosaico
├── randomizar.py         genera casos de prueba (mosaico + ground truth)
├── evaluar.py            evaluación con ground truth (A_pos, A_adj)
├── visualizar.py         rellena las franjas para ver la imagen continua
├── demo.py               flujo completo de ejemplo
├── requirements.txt
├── imagenes/             imágenes de ejemplo (coffee.png, rocket.png)
├── datos/                descargar_datos.py (las imágenes descargadas no se suben)
├── experimentos/         scripts que generan las tablas y figuras del informe
├── resultados/           números de cada experimento (.json)
├── figuras/              figuras de cada experimento (.png)
└── mosaico/              paquete con toda la lógica
    ├── geometria.py      convención de crop/interleave, validación de rangos, índices
    ├── imagenes.py       lectura/escritura como RGB uint8
    ├── randomizador.py   cortar, armar y desordenar mosaicos, ground truth
    ├── evaluacion.py     métricas A_pos y A_adj
    ├── interleave.py     estimación automática de d y extracción de parches
    ├── compatibilidad.py descriptores de borde y medida MGC
    ├── visualizacion.py  relleno de franjas: lineal en las franjas, bilineal en los cruces
    └── ensamblador.py    normalización, armado voraz, búsqueda local, segmentos, bonus
```

---

## 3. Flujo de uso completo

```bash
# 1. Crear un caso: imagen, R, C, d, semilla
python randomizar.py imagenes/coffee.png 5 7 3 0 --salida caso

# 2. Reconstruirlo: solo mosaico, R, C y anclaje (el anclaje lo imprime el paso 1)
python ensamblar.py caso/mosaico.png 5 7 4 6 3 4 --salida salida --visualizar

# 3. Evaluarlo con el ground truth (solo después de ensamblar)
python evaluar.py salida/resultado.json caso/gt/gt.json
```

Las carpetas `caso/`, `salida/` y `demo/` están en `.gitignore`: se pueden usar libremente
para pruebas.

---

## 4. Ensamblador (`ensamblar.py`)

### Entradas obligatorias

```bash
python ensamblar.py MOSAICO R C RS CS RT CT --salida CARPETA
```

| Entrada | Descripción |
|---|---|
| `MOSAICO` | imagen desordenada, RGB de 8 bits. Usar PNG o TIF (con JPEG las franjas dejan de ser cero exacto) |
| `R C` | filas y columnas de la grilla |
| `RS CS RT CT` | anclaje: la pieza de la celda (RS, CS) del mosaico va en la celda (RT, CT) de la imagen correcta |

**Convención de índices:** en la línea de comandos y en todos los archivos se usan índices
**1-based** (filas 1..R, columnas 1..C), igual que el enunciado. Internamente el código usa
0-based; la conversión está en `mosaico/geometria.py`.

### Opciones

| Opción | Por defecto | Descripción |
|---|---|---|
| `--salida CARPETA` | `salida` | carpeta de resultados |
| `--caso caso.json` | — | toma R, C y el anclaje del archivo público del randomizador |
| `--sin-anclaje` | — | **modo bonus**: reconstruye sin usar el anclaje |
| `--visualizar` | — | guarda también la imagen con las franjas rellenadas (lineal y bilineal) |
| `--config JSON` | ver tabla | cambia la configuración por defecto del ensamblador |

### Salidas (en `CARPETA/`)

| Archivo | Contenido |
|---|---|
| `reconstruida.png` | imagen reordenada, mismo tamaño que la entrada (franjas en cero) |
| `P_estimada.txt` | matriz P de R×C: en cada celda, el índice k = (r_s − 1)·C + c_s de la pieza del mosaico que se puso ahí |
| `resultado.json` | P, d estimado, tiempos por etapa (s) y diagnóstico: puntaje de cada candidato de d, modo de estimación, energía y solución elegida, configuración usada |
| `visualizacion.png` | solo con `--visualizar` |

### Configuración (`--config`)

Valores por defecto (`CONFIG_DEFECTO` en `mosaico/ensamblador.py`). El benchmark se corre
siempre con estos valores; `--config` es solo para experimentar.

| Clave | Defecto | Significado |
|---|---|---|
| `metodo` | `"mgc"` | medida de compatibilidad: `mgc` (Mahalanobis del gradiente) |
| `espacio` | `"lab"` | espacio de color de los bordes: `lab` o `rgb` |
| `normalizacion` | `"segundo"` | `segundo` (razón a la 2ª mejor alternativa), `mediana`, `ninguna` |
| `tau` | `0.5` | suavizado de la normalización (fracción de la mediana de las mejores uniones) |
| `suavizado_aditivo` | `true` | usa (D+τ)/(D₂+τ): las piezas casi idénticas quedan neutras |
| `semillas_extra` | `6` | semillas del marco flotante; solo se usan en el modo sin anclaje |
| `refinar` | `true` | búsqueda local (intercambios y desplazamientos de bloques) |
| `segmentos` | `true` | re-ensamblado por segmentos (vecindad grande) |
| `max_iter_refinamiento` | `50` | máximo de rondas de la búsqueda local |

Ejemplo (sin etapas de mejora):

```bash
# Linux, Mac, Git Bash o PowerShell 7
python ensamblar.py caso/mosaico.png --caso caso/caso.json --config '{"refinar": false, "segmentos": false}'

# Windows PowerShell 5.1: las comillas internas se escapan con \"
python ensamblar.py caso/mosaico.png --caso caso/caso.json --config '{\"refinar\": false, \"segmentos\": false}'
```

### Uso desde Python

```python
from mosaico.imagenes import leer_rgb
from mosaico.ensamblador import ensamblar

res = ensamblar(leer_rgb('caso/mosaico.png'), R=5, C=7, anclaje=(4, 6, 3, 4))
res['imagen'], res['P'], res['d'], res['tiempos'], res['diagnostico']

res_bonus = ensamblar(leer_rgb('caso/mosaico.png'), 5, 7, anclaje=None)   # sin anclaje
```

---

## 5. Randomizador (`randomizar.py`)

```bash
python randomizar.py IMAGEN R C D SEMILLA --salida CARPETA
```

Hace el crop centrado de R·⌊H₀/R⌋ × C·⌊W₀/C⌋, corta los R·C parches útiles de
(⌊H₀/R⌋ − d) × (⌊W₀/C⌋ − d), los pone en celdas de ceros (q = ⌊d/2⌋ ceros antes del parche y
q + 1 después), los desordena y sortea un anclaje. Con la misma semilla se obtiene exactamente
el mismo caso. Rechaza las configuraciones fuera del rango oficial (R o C fuera de 4..9,
parches fuera de 64..512 px, d ∉ {0, 1, 3, 5}); `--no-estricto` desactiva esa validación para
pruebas.

| Archivo | Contenido | ¿Lo ve el ensamblador? |
|---|---|---|
| `mosaico.png` | mosaico desordenado | sí |
| `caso.json` | R, C y anclaje (1-based) | sí |
| `gt/gt.json` | P_GT, d, semilla, geometría y crop | **no** (solo `evaluar.py`) |
| `gt/referencia.png` | imagen correcta con franjas en cero | no |

`P_GT` usa la misma convención que la salida P del ensamblador: `P_GT[r, c]` es el índice k de
la pieza del mosaico que va en la celda (r, c) de la imagen correcta. Así A_pos se calcula
comparando directamente las dos matrices.

---

## 6. Evaluación (`evaluar.py`)

```bash
python evaluar.py RESULTADO GT
python evaluar.py salida/resultado.json caso/gt/gt.json
```

`RESULTADO` es `resultado.json` (o `P_estimada.txt`) y `GT` es `gt/gt.json`. Calcula:

- **A_pos**: fracción de piezas en su celda correcta.
- **A_adj**: fracción de las R(C−1) + (R−1)C adyacencias verdaderas (izquierda→derecha y
  arriba→abajo) presentes en la reconstrucción, aunque el par esté desplazado.
- **perfecta**: si A_pos = 1; y, con `resultado.json`, si d se estimó bien.

Muestra las métricas y las guarda en `evaluacion.json`, junto a `RESULTADO`.

---

## 7. Visualización (`visualizar.py`)

```bash
python visualizar.py RECONSTRUIDA R C [--d D] [--salida ARCHIVO]
python visualizar.py salida/reconstruida.png 5 7 --salida salida/vis.png
```

Rellena las franjas solo para visualizar (la evaluación es sobre el orden de los parches). Si no
se da `--d`, se estima igual que en el ensamblador.

Las franjas se rellenan con interpolación lineal entre los bordes de los parches y bilineal en los
cruces (el mínimo pedido en el enunciado).

El borde externo de la imagen se rellena repitiendo el valor del borde.

---

## 8. Demo (`demo.py`)

```bash
python demo.py                                  # coffee.png, 5x7, d = 3, semilla 0
python demo.py imagenes/rocket.png 5 6 5 3      # IMAGEN R C D SEMILLA
```

Ejecuta randomizar → ensamblar (con visualización) → evaluar y guarda todo en `demo/`.
Sirve como prueba rápida después de instalar. En la demostración en vivo se usa directamente
`ensamblar.py` con el mosaico entregado.

---

## 9. Reproducir las tablas y figuras del informe

Todos los números, tablas y figuras del informe final se generan con los scripts de
`experimentos/`. Primero se descargan las imágenes (Urban100, BSD100, Set14 y un panorama
cúbico, unos 165 MB):

```bash
python datos/descargar_datos.py
```

Luego se corren los experimentos en este orden (`exp6` usa los resultados de `exp4`):

```bash
python experimentos/exp1_interleave.py
python experimentos/exp2_compatibilidad.py
python experimentos/exp4_benchmark.py
python experimentos/exp4_benchmark.py desarrollo
python experimentos/exp3_ablacion.py
python experimentos/exp5_visualizacion.py
python experimentos/exp6_figuras.py
python experimentos/resumen_informe.py
```

| Script | Qué mide | Salidas | En el informe |
|---|---|---|---|
| `exp1_interleave.py` | estimación de d, también con contenido negro, casos no identificables y JPEG | `resultados/exp1_interleave.json`, `figuras/exp1_ejemplo_adversarial.png` | Fig. 2 y resultados de interleave |
| `exp2_compatibilidad.py` | exactitud del mejor vecino de la MGC (RGB y Lab) según d | `resultados/exp2_compatibilidad.json`, `figuras/exp2_compatibilidad.png` | Fig. 3a |
| `exp4_benchmark.py` | benchmark con y sin anclaje (prueba o desarrollo), tiempos y memoria | `resultados/exp4_benchmark_prueba.json`, `resultados/exp4_benchmark_desarrollo.json`, `figuras/exp4_tiempos.png` | Tabla 1, eficiencia |
| `exp3_ablacion.py` | aporte de cada etapa del ensamblador y tipo de falla | `resultados/exp3_ablacion.json` | Tabla 2 |
| `exp5_visualizacion.py` | error del relleno lineal/bilineal frente al contenido perdido | `resultados/exp5_visualizacion.json`, `figuras/exp5_visualizacion.png` | resultados de visualización |
| `exp6_figuras.py` | ejemplo completo y caso de falla | `resultados/exp6_figuras.json`, `figuras/exp6_ejemplo.png`, `figuras/exp6_falla.png` | Fig. 1 y Fig. 3b |
| `resumen_informe.py` | imprime todos los números del informe a partir de `resultados/` | — | texto y tablas |

Cada script tarda entre 1 y 3 minutos. Las semillas son fijas, así que las exactitudes salen
iguales en cualquier computador; los tiempos y la memoria dependen del equipo. En Windows, la
memoria se mide solo si está instalado `psutil` (`pip install psutil`).

---

## 10. Resumen del método

1. **Interleave.** Con R y C conocidos, cada candidato d predice exactamente qué filas y
   columnas locales de cada celda son separación. Se elige el mayor d cuyas franjas son cero en
   *todas* las celdas y en ambas direcciones (los candidatos están anidados). El contenido negro
   de la imagen no engaña al criterio porque, tras desordenar, no aparece en la misma fila local
   de todas las piezas. Si ningún d > 0 es exactamente consistente (por ejemplo, un mosaico en
   JPEG), un modo tolerante usa el perfil de brillo medio por fila local.
2. **Compatibilidad.** Solo se comparan los bordes, en CIE L\*a\*b\*, con la distancia de
   Mahalanobis del gradiente (MGC): el salto que cruza la unión, dividido por d + 1, se compara
   con la media y covarianza 3×3 del gradiente del borde, desde ambos lados. Los costos se
   normalizan respecto de la segunda mejor alternativa de ambas piezas.
3. **Ensamblaje.** Se minimiza la energía (suma de costos de todas las uniones): armado voraz
   (greedy) por confianza desde el anclaje, búsqueda local (intercambios y desplazamientos
   cíclicos de bloques) y re-ensamblado por segmentos.
4. **Sin anclaje (bonus).** Sin celda fija, el armado se hace en marco flotante desde varias
   semillas (las piezas con más "mejores amigos") y se elige la solución de menor energía. La
   posición absoluta queda determinada porque la caja final debe medir exactamente R×C.

---

## 11. Limitaciones conocidas

- Texturas muy repetitivas (fachadas, rejas), simetrías y regiones uniformes generan piezas
  casi intercambiables; ahí la medida puede preferir un orden incorrecto.
- Si **todas** las piezas tuvieran su primera y última fila/columna exactamente en cero, el
  mosaico sería idéntico píxel a píxel al de un d mayor (caso no identificable). El estimador
  devuelve el mayor d consistente.
- Con mosaicos guardados en JPEG el modo tolerante estima bien d, pero el ensamblaje pierde
  exactitud porque la compresión contamina los bordes. Se recomienda PNG o TIF.

---

## 12. Uso de IA

Los scripts de `experimentos/` y `datos/descargar_datos.py` fueron generados con un asistente de
IA (Claude) para automatizar las pruebas del informe. Estos scripts crean los casos de prueba,
corren el ensamblador sobre cientos de mosaicos y guardan los resultados y las figuras.

Antes de usarlos revisé qué casos genera y qué mide cada script. Luego los ejecuté todos y
verifiqué que sus resultados.

En el resto del código, la IA se usó como apoyo para discutir alternativas de diseño y para
proponer y depurar partes del código, tal como se declara en el informe.
