"""Entrena el System 1 con parada temprana (early stopping).
Solo aprende la clase (Lychrel o número de iteraciones); el palíndromo lo
calcula el System 2. Funciona con el dataset.pt de la versión anterior.

GPU con pesos preentrenados de mmBERT (7.6 GB, bs 64):
    PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True python train.py \\
        --pretrained jhu-clsp/mmBERT-small --device cuda --bf16 --epochs 3 --bs 64 --lr 5e-5
Desde cero:
    python train.py --epochs 10 --bs 256 --lr 1e-3

Cada --eval_every pasos evalúa en el conjunto de validación (familias que no
están en train, mezcla de 1..999999 y 7-12 dígitos). Guarda en --out solo el
MEJOR checkpoint según --metrica y se detiene si no mejora en --paciencia
evaluaciones seguidas. El último estado queda en <out>_ultimo.pt.
"""
import argparse, time, math, json, torch, torch.nn.functional as F
from system1 import System1
from evaluate import evaluate

ap = argparse.ArgumentParser()
ap.add_argument("--data", default="dataset.pt")
ap.add_argument("--minutes", type=float, default=None, help="presupuesto de tiempo")
ap.add_argument("--epochs", type=float, default=None, help="o número de épocas (tope; puede parar antes)")
ap.add_argument("--bs", type=int, default=256)
ap.add_argument("--lr", type=float, default=1e-3, help="1e-3 desde cero; ~5e-5 con preentrenado")
ap.add_argument("--weight_decay", type=float, default=0.01)
ap.add_argument("--label_smoothing", type=float, default=0.05, help="evita que la pérdida se vaya a 0")
ap.add_argument("--hidden", type=int, default=256)
ap.add_argument("--layers", type=int, default=6)
ap.add_argument("--pretrained", default=None, help="p. ej. jhu-clsp/mmBERT-small o jhu-clsp/mmBERT-base")
ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
ap.add_argument("--bf16", action="store_true", help="autocast bf16 (GPU)")
ap.add_argument("--eval_every", type=int, default=2500)
ap.add_argument("--eval_n", type=int, default=20000, help="filas de validación por evaluación")
ap.add_argument("--metrica", default="score",
                help="score = promedio de acc_clase_total, lychrel_f1 e iter_exacta_no_lychrel; "
                     "o cualquier clave de evaluate()")
ap.add_argument("--paciencia", type=int, default=4, help="evaluaciones sin mejora antes de parar")
ap.add_argument("--min_delta", type=float, default=0.002, help="mejora mínima que cuenta")
ap.add_argument("--out", default="system1.pt")
a = ap.parse_args()
if a.minutes is None and a.epochs is None: a.epochs = 3
torch.manual_seed(0)
D = torch.load(a.data)
a.P = 0                                                 # sin cabeza de palíndromo
tr = D["train"]; N = len(tr["y"])                       # se queda en CPU (uint8/int16); se sube por lote
val = D["val"] if "val" in D else D["test"]
if a.pretrained:
    model = System1(pretrained=a.pretrained, P=a.P)
else:
    model = System1(hidden=a.hidden, layers=a.layers, heads=a.hidden // 64, inter=2 * a.hidden, P=a.P)
model.to(a.device)
print("params", sum(p.numel() for p in model.parameters()), "device", a.device, "train", N, "P", a.P)
opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=a.weight_decay)
steps_per_epoch = N // a.bs
est_total = int(a.epochs * steps_per_epoch) if a.epochs else None
budget = a.minutes * 60 if a.minutes else float("inf")
last_path = a.out[:-3] + "_ultimo.pt" if a.out.endswith(".pt") else a.out + "_ultimo"


def save(path, extra=None):
    torch.save({"state": model.state_dict(), "args": vars(a), **(extra or {})}, path)


def puntaje(m):
    if a.metrica == "score":
        return (m["acc_clase_total"] + m["lychrel_f1"] + m["iter_exacta_no_lychrel"]) / 3
    return m[a.metrica]


dev = a.device
batch = lambda k, b: tr[k][b].to(dev, non_blocking=True).long()
best, best_step, sin_mejora = -1.0, 0, 0
t0 = time.time(); step = 0; done = False
while not done:
    perm = torch.randperm(N)
    for i in range(0, N - a.bs, a.bs):
        b = perm[i:i + a.bs]
        model.train()
        with torch.autocast(device_type=dev.split(":")[0], dtype=torch.bfloat16, enabled=a.bf16):
            cl, _ = model(batch("ids", b), batch("att", b), batch("ms", b))
        loss = loss_c = F.cross_entropy(cl.float(), batch("y", b), label_smoothing=a.label_smoothing)
        el = time.time() - t0
        if est_total is None and step == 200: est_total = int(200 * budget / el)
        frac = min(1.0, step / est_total) if est_total else 0.0
        lr = a.lr * min(1.0, step / 200) * (0.5 * (1 + math.cos(math.pi * frac)))
        for g in opt.param_groups: g["lr"] = lr
        opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step()
        step += 1
        if step % 500 == 0:
            print(f"step {step} ep {step/steps_per_epoch:.2f} t {el/60:.1f}m lr {lr:.2e} "
                  f"loss_cls {loss_c.item():.3f}", flush=True)
        if step % a.eval_every == 0:
            m = evaluate(model, val, max_n=a.eval_n); s = puntaje(m)
            if s > best + a.min_delta:
                best, best_step, sin_mejora = s, step, 0
                save(a.out, {"step": step, "val": m}); tag = "MEJOR, guardado"
            else:
                sin_mejora += 1; tag = f"sin mejora {sin_mejora}/{a.paciencia}"
            print(json.dumps({"step": step, a.metrica: round(s, 4), **m}), "|", tag, flush=True)
            save(last_path)
            if sin_mejora >= a.paciencia:
                print(f"parada temprana: mejor {a.metrica} {best:.4f} en el paso {best_step}"); done = True; break
        if el > budget or (est_total and a.epochs and step >= est_total):
            done = True; break
if best < 0:                                            # nunca evaluó: guarda lo que haya
    save(a.out)
save(last_path)
print(f"final steps {step}; mejor checkpoint (paso {best_step}) en {a.out}; último en {last_path}")
