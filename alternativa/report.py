"""Uso: python report.py [system1.pt] [--data dataset.pt]
Escribe resultados.json y muestra el resumen."""
import argparse, json, torch
from system1 import load_checkpoint, predict
from evaluate import evaluate, by_iteration, by_length
from oracle import reverse_and_add

ap = argparse.ArgumentParser()
ap.add_argument("ckpt", nargs="?", default="system1.pt")
ap.add_argument("--data", default="dataset.pt")
a = ap.parse_args()
torch.set_num_threads(4)
m = load_checkpoint(a.ckpt, "cuda" if torch.cuda.is_available() else "cpu")
D = torch.load(a.data)
g = torch.Generator().manual_seed(0)
idx = torch.randperm(len(D["train"]["y"]), generator=g)[:50000]
res = {"train_muestra_50k": evaluate(m, {k: v[idx] for k, v in D["train"].items()}),
       "test_familias_no_vistas_1a999999": evaluate(m, D["test"])}
if "test_largos" in D:
    res["test_familias_no_vistas_7a12_digitos"] = evaluate(m, D["test_largos"])
    res["test_por_digitos"] = by_length(m, D["test_largos"])
else:
    res["ood_7_digitos"] = evaluate(m, D["ood"])
res["test_por_iteraciones"] = by_iteration(m, D["test"])
casos = []
for n in [12, 56, 89, 98, 187, 196, 295, 394, 879, 1186, 4994, 10911, 10677, 1005499526, 307891929990]:
    r = predict(m, n); k, p = reverse_and_add(n); r["real"] = {"iteraciones": k, "palindromo": p}; casos.append(r)
res["casos"] = casos
json.dump(res, open("resultados.json", "w"), indent=1, ensure_ascii=False)
print(json.dumps({k: v for k, v in res.items() if k != "test_por_iteraciones"}, indent=1, ensure_ascii=False))
