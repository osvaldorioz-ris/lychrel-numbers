# System 2: verificador exacto (C++ + pybind11)

El System 1 propone y prioriza; el System 2 decide con el algoritmo exacto de invertir y sumar.

- **Núcleo en C++** (`src/lychrel_s2.cpp`): los números son arreglos de dígitos `uint8_t` con acarreo a mano, sin GMP. Límite configurable (por defecto 1000). Convención: al menos una iteración (11 → 22 = 1).
- **Caché de trayectorias**:
  - Si un número cae en un estado de una trayectoria que ya llegó a palíndromo, el resultado sale directo (j + pasos restantes).
  - Si cae en una trayectoria sin palíndromo (la del 196, por ejemplo), es un **hijo** de esa **familia**: se reporta la semilla y el paso de unión, y solo se calculan los pasos que falten al final (casi nunca hace falta). El resultado sigue siendo exacto.
  - "Semilla nueva" significa nueva para el caché: depende del orden en que se consulten los números (para semillas en sentido estricto, recorre en orden ascendente).
- **API por lotes** que libera el GIL. Acepta `int` de Python de cualquier tamaño o `str`.
- **Integración** (`system2.py`): toma predicciones del System 1, verifica **todas** con el algoritmo exacto y guarda las correcciones como ejemplos difíciles.

## Compilar
```bash
pip install -r requirements.txt
python setup.py build_ext --inplace        # genera lychrel_s2.*.so / .pyd aquí mismo
```
Con CMake:
```bash
cmake -S . -B build -Dpybind11_DIR=$(python -m pybind11 --cmakedir)
cmake --build build --config Release       # deja el módulo junto a system2.py
```
En Windows hace falta Visual Studio Build Tools. Si el módulo no está compilado, `system2.py` usa un respaldo en Python puro (más lento y sin caché).

## Uso desde Python
```python
import lychrel_s2
v = lychrel_s2.Verificador(limite=1000)          # usar_cache=True, max_cache=5_000_000
v.verificar(89)         # <89: palíndromo 8813200023188 en 24 iteraciones>
v.verificar(196)        # <196: candidato Lychrel (límite 1000), semilla nueva>
v.verificar(295)        # <295: candidato Lychrel (límite 1000), familia 196 desde el paso 1>
v.verificar(89, 10)     # verificación rápida con límite 10
r = v.verificar_lote(range(1, 100000))
r[88].a_dict()          # n, palindromo, iteraciones, valor, candidato_lychrel, limite, por_cache, familia, paso_union
```

## System 1 + System 2
```bash
python system2.py 12 89 196 10911                                   # solo System 2
python system2.py 12 89 196 10911 --ckpt ../alternativa/system1.pt  # System 1 + System 2
python system2.py --rango 1 1000000 --ckpt ../alternativa/system1.pt --resumen
python system2.py --aleatorios 50000 --digitos 7 12 --ckpt ../alternativa/system1.pt --resumen
python system2.py --predicciones preds.jsonl                        # predicciones ya hechas, un JSON por línea
```
Cada predicción es un dict como el de `alternativa/system1.predict()`: `n`, `candidato_lychrel`, `p_llega` (o `p_lychrel`), `iteraciones`, `palindromo`. Con `--ckpt` las predicciones se hacen por lotes; los números de más de 12 dígitos se omiten con un aviso.

**Verificación siempre completa**: cada número pasa por el algoritmo exacto hasta `--limite` (1000), sin importar la confianza del System 1. Se compara la clase y el número exacto de iteraciones. **El palíndromo lo calcula el System 2**: cada salida trae `candidato_lychrel`, `iteraciones` y `palindromo` exactos, más lo que dijo el System 1 en `s1`. (Si se usa un checkpoint viejo que sí propone palíndromo, también se compara.) La confianza del System 1 solo se reporta. Al final imprime un resumen (`total`, `aciertos`, `errores_por_tipo`).

**Correcciones**: cada discrepancia agrega una fila a `correcciones.csv` con `n, iteraciones (-1 = Lychrel), palindromo, familia` más lo que dijo el System 1 y el tipo de error (`falso_lychrel`, `lychrel_no_detectado` o `iteraciones`; `palindromo` solo con checkpoints viejos). `--registrar-aciertos` guarda también los aciertos (`tipo_error = ok`). Para reentrenar: `cd ../alternativa && python data.py --correcciones ../system2/correcciones.csv --rep 5`.

## Prueba rápida (hecha al entregar)
12 → 33 en 1; 89 → 8813200023188 en 24; 196 → candidato Lychrel; 10911 → palíndromo de 28 dígitos en 55. Coincide con `alternativa/oracle.py` en 1..19999 (en ambos órdenes) y 3000 números aleatorios de hasta 9 dígitos, con límites de 5 a 1000. En una CPU de nube, 1..99999 tardó 7.3 s sin caché y 0.34 s con caché.
