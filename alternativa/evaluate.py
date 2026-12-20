import torch
from system1 import IGNORE


@torch.no_grad()
def _run(model, d, n, bs=1024):
    model.eval(); dev = next(model.parameters()).device
    P, PAL = [], []
    for i in range(0, n, bs):
        s = slice(i, min(i + bs, n))
        cl, dl = model(d["ids"][s].to(dev), d["att"][s].to(dev), d["ms"][s].to(dev))
        P.append(cl.argmax(-1).cpu())
        if dl is not None: PAL.append(dl.argmax(-1).cpu())
    return torch.cat(P), (torch.cat(PAL) if PAL else None)


def _con_pal(pal, tp):
    return pal is not None and tp is not None and tp.dim() == 2 and tp.size(1) == pal.size(1)


def _metrics(p, y, pal, tp):
    n = len(y)
    if n == 0:
        return {"n": 0}
    ly_p, ly_y = p == 0, y == 0
    tp_ = (ly_p & ly_y).sum().item(); fp = (ly_p & ~ly_y).sum().item(); fn = (~ly_p & ly_y).sum().item()
    prec = tp_ / max(1, tp_ + fp); rec = tp_ / max(1, tp_ + fn)
    nl = ~ly_y
    mean = lambda x: round(x.float().mean().item(), 4) if x.numel() else None
    r = {
        "n": n,
        "acc_clase_total": mean(p == y),
        "baseline_clase_mas_frecuente": mean(y == torch.mode(y).values),
        "lychrel_precision": round(prec, 4), "lychrel_recall": round(rec, 4),
        "lychrel_f1": round(2 * prec * rec / max(1e-9, prec + rec), 4),
        "iter_exacta_no_lychrel": mean(p[nl] == y[nl]),
        "iter_pm1_no_lychrel": mean((p[nl] - y[nl]).abs() <= 1),
    }
    if _con_pal(pal, tp):              # solo checkpoints viejos con cabeza de palíndromo
        ok = nl & (tp[:, 0] != IGNORE)                   # filas cuyo palíndromo cabe en P casillas
        r["palindromo_exacto_no_lychrel"] = mean((pal[ok] == tp[ok]).all(-1))
        r["digito_acc_no_lychrel"] = mean(pal[ok] == tp[ok])
    return r


def evaluate(model, d, max_n=None, bs=1024):
    n = len(d["y"]) if max_n is None else min(max_n, len(d["y"]))
    p, pal = _run(model, d, n, bs)
    return _metrics(p, d["y"][:n].long(), pal, d["t"][:n].long())


def by_length(model, d, bs=1024):
    """Métricas por cantidad de dígitos de n (para ver hasta dónde generaliza)."""
    p, pal = _run(model, d, len(d["y"]), bs)
    y, tp = d["y"].long(), d["t"].long()
    lens = torch.tensor([len(str(int(x))) for x in d["n"]])
    out = {}
    for L in sorted(set(lens.tolist())):
        m = lens == L
        cp = _con_pal(pal, tp)
        r = _metrics(p[m], y[m], pal[m] if cp else None, tp[m] if cp else None)
        out[L] = {k: r[k] for k in ("n", "acc_clase_total", "baseline_clase_mas_frecuente", "lychrel_f1",
                                    "iter_exacta_no_lychrel", "iter_pm1_no_lychrel", "palindromo_exacto_no_lychrel")
                  if k in r}
    return out


def by_iteration(model, d, bs=1024):
    """Exactitud de clase (y del palíndromo en checkpoints viejos) según cuántas iteraciones requiere el número."""
    cls, pal = _run(model, d, len(d["y"]), bs)
    y, tp = d["y"].long(), d["t"].long()
    out = {}
    for k in sorted(set(y.tolist())):
        m = y == k
        out[k] = dict(n=int(m.sum()), clase_ok=round((cls[m] == k).float().mean().item(), 3))
        if _con_pal(pal, tp):
            out[k]["pal_ok"] = round((pal[m] == tp[m]).all(-1).float().mean().item(), 3)
    return out
