# System 1 con mmBERT para invertir-y-sumar (Lychrel)

Un codificador tipo mmBERT (arquitectura ModernBERT) mira los dígitos de `n` y, en una sola pasada (sin iterar), predice:
- **Cabeza CLS**: clase 0 = candidato Lychrel, clase k = llega a palíndromo en k iteraciones (1..64; 65 = ">64").
- **Cabeza MLM**: los dígitos del palíndromo, rellenando 48 casillas `[MASK]` (estilo BERT).

Acepta `n` de hasta 12 dígitos.

El algoritmo clásico (`oracle.py`) solo se usa para generar etiquetas y para auditar; el modelo nunca lo ejecuta.

## Archivos
- `oracle.py`: invertir-y-sumar con límite (por defecto 1000). Convención: al menos una iteración (11 → 22 = 1).
- `data.py`: genera `dataset.pt` con todos los números de 1..999,999 más una muestra aleatoria de 7 a 12 dígitos (100k por longitud por defecto) y, si se le pasa, las correcciones del System 2. Separa train / val / test por "familias" (los números con la misma primera suma n+rev(n) comparten trayectoria y van juntos), con un hash determinista, para que no haya fuga. Conjuntos: `train`, `val` (para la parada temprana), `test` (1..999,999) y `test_largos` (7 a 12 dígitos).
- `system1.py`: modelo, codificación y `predict()`. El límite se puede bajar al consultar.
- `train.py`: entrenamiento desde cero o con pesos de mmBERT, con **parada temprana**: evalúa en `val` cada `--eval_every` pasos, guarda en `system1.pt` solo el mejor checkpoint y se detiene tras `--paciencia` evaluaciones sin mejora. El último estado queda en `system1_ultimo.pt`. Usa `label_smoothing` 0.05 para que la pérdida no se vaya a 0.
- `evaluate.py`, `report.py`: métricas (F1 Lychrel, exactitud de iteraciones, palíndromo exacto), métricas por cantidad de dígitos y casos 12, 89, 196, 10911, etc.
- `predict.py`: consulta por línea de comandos.

## Uso
```bash
pip install -r requirements.txt
# 1) Datos: 1..999999 + 100k por longitud de 7 a 12 dígitos (~600k), límite 1000.
#    Tarda unos minutos con 8 núcleos; ~1.5 GB en RAM.
python data.py --procs 8
# 2) Entrenar en GPU de 7.6 GB (para solo si deja de mejorar en val):
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True python train.py \
    --pretrained jhu-clsp/mmBERT-small --device cuda --bf16 --epochs 3 --bs 64 --lr 5e-5
#    Desde cero: python train.py --epochs 10 --bs 256 --lr 1e-3
# 3) Medir y consultar
python report.py system1.pt
python predict.py 12 89 196 10911 --limit 1000 --verificar
# 4) Ciclo con el System 2: verifica todo y guarda los errores...
cd ../system2
python system2.py --aleatorios 50000 --digitos 7 12 --ckpt ../alternativa/system1.pt --resumen
python system2.py --rango 1 1000000 --ckpt ../alternativa/system1.pt --resumen
#    ...y se reentrena con esos ejemplos difíciles (repetidos 5 veces en train)
cd ../alternativa
python data.py --procs 8 --correcciones ../system2/correcciones.csv --rep 5
```
Opciones útiles de `data.py`: `--largos` (muestras por longitud), `--min_dig/--max_dig`, `--val/--test` (fracción de familias), `--hi`, `--limite`.
Opciones de `train.py`: `--eval_every 2500`, `--paciencia 4`, `--min_delta 0.002`, `--metrica score` (promedio de exactitud de clase, F1 Lychrel y palíndromo exacto en `val`; también acepta cualquier clave de `evaluate()`, como `acc_clase_total`), `--label_smoothing`, `--weight_decay`.

Con 1.5M de filas de train y `--bs 64` una época son ~23k pasos (~45 min en la GPU del último entrenamiento). Antes la validación dejó de mejorar hacia la época 1.5; la parada temprana corta sola ahí.

Los datos se guardan como uint8/int16 y se quedan en la RAM del CPU; a la GPU solo sube cada lote, así no compite con el modelo por los 7.6 GB.

Con `--pretrained`, los 15 tokens internos (dígitos, [CLS], [SEP], [MASK], [PAD], "_") se traducen a ids del tokenizador de mmBERT para usar sus embeddings.

## Notas y limitaciones
- `dataset.pt` y los checkpoints viejos (36 casillas) no son compatibles con el nuevo formato: hay que regenerar los datos. `load_checkpoint` sí carga un `system1.pt` viejo para compararlo.
- Si un palíndromo no cabe en 48 casillas, esa fila solo entrena la clase (la cabeza MLM la ignora). En muestras de 7 a 12 dígitos el más largo visto fue de ~35 dígitos.
- A 12 dígitos cerca del 60% de los números son candidatos Lychrel (contra ~1% en 1..999,999), así que el baseline cambia mucho por longitud: mira `test_por_digitos` en el reporte.
- Ser Lychrel es una propiedad "caótica": depende de toda la trayectoria. Espera buena exactitud en números de pocas iteraciones y mucho más baja en candidatos Lychrel de familias no vistas y en números largos. Mide siempre con el test por familias y el de 7 dígitos, no solo con la pérdida de entrenamiento.

Nota: Tanto el modelo como dataset se comprimieron, en el caso del modelo (system1.pt) se subdividió en bloques de 80 megas con el comando 
zip system1.zip  --out system1_div.zip -s 80m

Para restaurar usar:
zip -s 0 system1_div.zip --out system1.zip
unzip system1.zip
esto te entrega el system1.pt
lo mismo para dataset:
unzip dataset.zip


