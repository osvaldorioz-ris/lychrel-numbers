"""Genera el conjunto etiquetado (usa el algoritmo clásico SOLO aquí).

Mezcla:
  * todos los números de 1..HI-1 (por defecto 1..999,999), y
  * una muestra aleatoria de números de 7 a 12 dígitos (--largos por cada longitud),
  * opcional: las correcciones del System 2 (correcciones.csv), repetidas --rep veces.

Etiqueta = clase (0 = Lychrel, k = palíndromo en k iteraciones). El palíndromo
ya no es objetivo del System 1 (por defecto --P 0); lo calcula el System 2.
Un dataset.pt de la versión anterior (con 48 casillas) también sirve para train.py.

Separa train / val / test por "familia" (n y sus parientes con la misma primera
suma n + rev(n) comparten trayectoria y van juntos), así no hay fuga. La familia
se asigna con un hash determinista, así que las correcciones caen en el mismo
lado que su familia.

Uso:
  python data.py                                         # 1..999999 + 100k por longitud de 7 a 12 dígitos
  python data.py --largos 150000 --procs 8
  python data.py --correcciones ../system2/correcciones.csv --rep 5
"""
import argparse, csv, os, random, sys, time
import numpy as np, torch
from multiprocessing import Pool
from oracle import _label
from system1 import encode, target_digits, seq_len, MAX_IN, P as P_DEFAULT


def familia(n: int) -> float:
    """Número en [0, 1) fijo para cada familia (clave n + rev(n))."""
    key = n + int(str(n)[::-1])
    return ((key * 0x9E3779B97F4A7C15) & 0xFFFFFFFFFFFFFFFF) / 2.0**64


def lado(n, val, test):
    u = familia(n)
    return "val" if u < val else "test" if u < val + test else "train"


def build(rows, p):
    """rows: (n, k, palindromo) con k = -1 para Lychrel. Tensores compactos
    (uint8/int16) para que 2M de filas quepan en RAM; train/evaluate los pasan a long."""
    N, S = len(rows), seq_len(p)
    ids = np.zeros((N, S), np.uint8); att = np.zeros((N, S), np.uint8)
    ms = np.zeros(N, np.int16); y = np.zeros(N, np.int16); t = np.zeros((N, p), np.int16)
    for i, (n, k, pal) in enumerate(rows):
        a, b, c = encode(n, p)
        ids[i] = a; att[i] = b; ms[i] = c
        y[i] = 0 if k == -1 else min(k, 65)
        t[i] = target_digits(pal, k == -1, p)
    return dict(n=torch.tensor([r[0] for r in rows], dtype=torch.int64), ids=torch.from_numpy(ids),
                att=torch.from_numpy(att), ms=torch.from_numpy(ms), y=torch.from_numpy(y), t=torch.from_numpy(t))


def muestra_largos(rng, dmin, dmax, por_longitud):
    ns = []
    for d in range(dmin, dmax + 1):
        lo, hi = 10 ** (d - 1), 10 ** d
        vistos = set()
        while len(vistos) < min(por_longitud, hi - lo):
            vistos.add(rng.randrange(lo, hi))
        ns += sorted(vistos)
    return ns


def etiquetar(ns, lim, procs):
    with Pool(procs) as pool:
        return pool.starmap(_label, ((n, lim) for n in ns), chunksize=1000)


def leer_correcciones(path):
    rows = []
    with open(path, newline="") as f:
        for r in csv.DictReader(f):
            n = int(r["n"])
            if len(str(n)) <= MAX_IN:
                rows.append((n, int(r["iteraciones"]), r["palindromo"] or ""))
    return list({r[0]: r for r in rows}.values())       # sin duplicados


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--hi", type=int, default=1_000_000, help="rango completo 1..hi-1")
    ap.add_argument("--limite", type=int, default=1000)
    ap.add_argument("--largos", type=int, default=100_000, help="muestras por cada longitud de dígitos")
    ap.add_argument("--min_dig", type=int, default=7)
    ap.add_argument("--max_dig", type=int, default=12)
    ap.add_argument("--val", type=float, default=0.05, help="fracción de familias para validación")
    ap.add_argument("--test", type=float, default=0.10, help="fracción de familias para prueba")
    ap.add_argument("--correcciones", default=None, help="correcciones.csv del System 2")
    ap.add_argument("--rep", type=int, default=5, help="veces que se repite cada corrección en train")
    ap.add_argument("--P", type=int, default=P_DEFAULT,
                    help="casillas para el palíndromo; 0 = sin cabeza de palíndromo (por defecto)")
    ap.add_argument("--procs", type=int, default=os.cpu_count() or 4)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="dataset.pt")
    a = ap.parse_args()
    assert a.max_dig <= MAX_IN, f"--max_dig no puede pasar de {MAX_IN} (MAX_IN en system1.py)"
    rng = random.Random(a.seed); t0 = time.time()

    cortos = etiquetar(range(1, a.hi), a.limite, a.procs)
    print(f"1..{a.hi - 1}: {len(cortos)} etiquetados en {time.time() - t0:.0f}s", flush=True)
    ns_largos = [n for n in muestra_largos(rng, a.min_dig, a.max_dig, a.largos) if n >= a.hi]
    largos = etiquetar(ns_largos, a.limite, a.procs)
    print(f"{a.min_dig}-{a.max_dig} dígitos: {len(largos)} etiquetados en {time.time() - t0:.0f}s", flush=True)

    sp = {k: [] for k in ("train", "val", "test", "test_largos")}
    for r in cortos:
        s = lado(r[0], a.val, a.test); sp["test" if s == "test" else s].append(r)
    for r in largos:
        s = lado(r[0], a.val, a.test); sp["test_largos" if s == "test" else s].append(r)

    if a.correcciones:
        corr = leer_correcciones(a.correcciones)
        usar = [r for r in corr if lado(r[0], a.val, a.test) == "train"]
        sp["train"] += usar * a.rep
        print(f"correcciones: {len(usar)} de {len(corr)} van a train (x{a.rep}); "
              f"{len(corr) - len(usar)} son de familias de val/test y se omiten")

    rng.shuffle(sp["val"])                                  # val mezcla cortos y largos
    for k, v in sp.items():
        ly = sum(r[1] == -1 for r in v)
        print(f"{k:12s} {len(v):8d} filas, {ly / max(1, len(v)):.1%} candidatos Lychrel")
    out = {k: build(v, a.P) for k, v in sp.items()}
    out["ood"] = out["test_largos"]                         # alias para scripts viejos
    out["meta"] = dict(vars(a), P=a.P)
    torch.save(out, a.out)
    print(f"guardado {a.out} en {time.time() - t0:.0f}s")
