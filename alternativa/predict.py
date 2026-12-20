"""Uso: python predict.py 12 89 196 10911 [--limit 1000] [--ckpt system1.pt]
Respuesta del System 1 (una sola pasada de la red, sin invertir-y-sumar)."""
import argparse, torch
from system1 import load_checkpoint, predict, MAX_IN

ap = argparse.ArgumentParser()
ap.add_argument("numeros", nargs="+", type=int)
ap.add_argument("--limit", type=int, default=1000)
ap.add_argument("--ckpt", default="system1.pt")
ap.add_argument("--verificar", action="store_true",
                help="(opcional) compara contra el algoritmo clásico, solo para auditar")
a = ap.parse_args()
m = load_checkpoint(a.ckpt, "cuda" if torch.cuda.is_available() else "cpu")
for n in a.numeros:
    if len(str(n)) > MAX_IN:
        print({"n": n, "error": f"más de {MAX_IN} dígitos; el System 1 no acepta este número"}); continue
    r = predict(m, n, a.limit)
    if a.verificar:
        from oracle import reverse_and_add
        k, p = reverse_and_add(n, a.limit)
        r["real"] = {"iteraciones": k, "palindromo": p}
    print(r)
