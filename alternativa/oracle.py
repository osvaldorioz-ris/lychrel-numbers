"""Algoritmo clásico de invertir-y-sumar. SOLO se usa para generar etiquetas
y para evaluar al System 1; el modelo nunca lo ejecuta al predecir."""
import sys
from multiprocessing import Pool

DEFAULT_LIMIT = 1000


def reverse_and_add(n: int, limit: int = DEFAULT_LIMIT):
    """Devuelve (iteraciones, palindromo) o (None, None) si a las `limit`
    iteraciones no aparece palíndromo (candidato a Lychrel).
    Convención estándar: siempre se hace al menos una iteración
    (11 -> 22 cuenta como 1 iteración)."""
    s = str(n)
    for k in range(1, limit + 1):
        s = str(int(s) + int(s[::-1]))
        if s == s[::-1]:
            return k, s
    return None, None


def _label(n, limit=DEFAULT_LIMIT):
    k, p = reverse_and_add(n, limit)
    return n, (k if k is not None else -1), (p or "")


def label_range(lo, hi, limit=DEFAULT_LIMIT, procs=4):
    with Pool(procs) as pool:
        return pool.starmap(_label, ((n, limit) for n in range(lo, hi)), chunksize=2000)


if __name__ == "__main__":
    for n in map(int, sys.argv[1:]):
        print(n, reverse_and_add(n))
