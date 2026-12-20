"""System 2: recibe las predicciones del System 1 (clase e iteraciones) y
verifica TODAS con el algoritmo exacto (módulo C++ lychrel_s2). El palíndromo
lo calcula siempre el System 2. Cada discrepancia de clase o de iteraciones va
a correcciones.csv como ejemplo difícil para reentrenar.

Uso:
  python system2.py 12 89 196 10911                                  # solo System 2
  python system2.py 12 89 196 --ckpt ../alternativa/system1.pt        # System 1 + System 2
  python system2.py --rango 1 100000 --ckpt ../alternativa/system1.pt --resumen
  python system2.py --aleatorios 50000 --digitos 7 12 --ckpt ../alternativa/system1.pt --resumen
  python system2.py --predicciones preds.jsonl                        # predicciones ya hechas (un dict por línea)
"""
import argparse, csv, json, os, random, sys

try:
    import lychrel_s2
    Verificador = lychrel_s2.Verificador
except ImportError:  # respaldo en Python puro (sin caché), por si no se compiló el módulo
    print("aviso: lychrel_s2 no está compilado; uso el respaldo en Python (más lento, sin caché)", file=sys.stderr)

    class _R(dict):
        __getattr__ = dict.__getitem__
        def a_dict(self): return dict(self)

    class Verificador:
        def __init__(self, limite=1000, usar_cache=True, max_cache=0):
            self.limite = limite
        def verificar(self, n, limite=0):
            L = limite if limite > 0 else self.limite
            s = str(int(str(n)))
            r = _R(n=s, palindromo=False, iteraciones=-1, valor="", candidato_lychrel=True,
                   limite=L, por_cache=False, familia="", paso_union=-1)
            for k in range(1, L + 1):
                s = str(int(s) + int(s[::-1]))
                if s == s[::-1]:
                    r.update(palindromo=True, iteraciones=k, valor=s, candidato_lychrel=False)
                    break
            return r
        def verificar_lote(self, ns, limite=0):
            return [self.verificar(n, limite) for n in ns]


def normalizar(pred):
    """Acepta la salida de alternativa/system1.predict() (p_llega) o un dict con
    p_lychrel. Devuelve (n, pred_lychrel, pred_iter, pred_pal, confianza)."""
    lyc = bool(pred.get("candidato_lychrel", False))
    if "p_llega" in pred:
        conf = 1 - pred["p_llega"] if lyc else pred["p_llega"]
    elif "p_lychrel" in pred:
        conf = pred["p_lychrel"] if lyc else 1 - pred["p_lychrel"]
    else:
        conf = 0.0
    return int(pred["n"]), lyc, pred.get("iteraciones"), pred.get("palindromo"), float(conf)


class System2:
    """Verifica SIEMPRE, para cada número, con el algoritmo exacto hasta el
    límite: clase (Lychrel o no), número exacto de iteraciones y palíndromo
    dígito por dígito. La confianza del System 1 solo se reporta; ya no decide
    qué se verifica."""

    def __init__(self, limite=1000, registro="correcciones.csv", registrar_aciertos=False):
        self.v = Verificador(limite)
        self.registro = registro
        self.registrar_aciertos = registrar_aciertos
        self.conteo = {}

    @staticmethod
    def comparar(lyc, k, pal, r):
        if lyc != r.candidato_lychrel:
            return "falso_lychrel" if lyc else "lychrel_no_detectado"
        if lyc:
            return ""
        errores = []
        if k != r.iteraciones:
            errores.append("iteraciones")
        if pal is not None and pal != r.valor:  # solo si el System 1 propuso palíndromo (checkpoints viejos)
            errores.append("palindromo")
        return "+".join(errores)

    def decidir_lote(self, preds):
        datos = [normalizar(p) for p in preds]
        reales = self.v.verificar_lote([d[0] for d in datos])   # verificación completa, por lote
        salida = []
        for (n, lyc, k, pal, conf), r in zip(datos, reales):
            error = self.comparar(lyc, k, pal, r)
            self.conteo[error or "ok"] = self.conteo.get(error or "ok", 0) + 1
            if self.registro and (error or self.registrar_aciertos):
                self._registrar(n, r, lyc, k, pal, conf, error)
            s1 = {"candidato_lychrel": lyc, "iteraciones": k}
            if pal is not None:
                s1["palindromo"] = pal
            # El palíndromo lo calcula siempre el System 2 (exacto); el System 1 solo da clase e iteraciones.
            salida.append({"n": n, "candidato_lychrel": r.candidato_lychrel,
                           "iteraciones": None if r.candidato_lychrel else r.iteraciones,
                           "palindromo": None if r.candidato_lychrel else r.valor,
                           "confianza_s1": round(conf, 4), "s1": s1, "correccion": error or None,
                           "decision": r.a_dict()})
        return salida

    def decidir(self, pred):
        return self.decidir_lote([pred])[0]

    def _registrar(self, n, r, lyc, k, pal, conf, error):
        """Mismo formato que las etiquetas (n, iteraciones o -1, palíndromo) más
        columnas del System 1, para reentrenar con ejemplos difíciles
        (alternativa/data.py --correcciones correcciones.csv)."""
        nuevo = not os.path.exists(self.registro)
        with open(self.registro, "a", newline="") as f:
            w = csv.writer(f)
            if nuevo:
                w.writerow(["n", "iteraciones", "palindromo", "familia", "s1_lychrel", "s1_iteraciones",
                            "s1_palindromo", "s1_confianza", "tipo_error"])
            w.writerow([n, r.iteraciones if not r.candidato_lychrel else -1, r.valor, r.familia, int(lyc),
                        k if k is not None else "", pal or "", round(conf, 4), error or "ok"])


def numeros_de_entrada(a):
    ns = list(a.numeros)
    if a.rango:
        ns += list(range(a.rango[0], a.rango[1]))
    if a.aleatorios:
        rng = random.Random(a.semilla)
        lo, hi = a.digitos
        ns += [rng.randrange(10 ** (d - 1), 10 ** d) for d in (rng.randint(lo, hi) for _ in range(a.aleatorios))]
    return ns


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("numeros", nargs="*", type=int)
    ap.add_argument("--rango", nargs=2, type=int, metavar=("DESDE", "HASTA"), help="agrega DESDE..HASTA-1")
    ap.add_argument("--aleatorios", type=int, default=0, help="agrega K números aleatorios")
    ap.add_argument("--digitos", nargs=2, type=int, default=[7, 12], metavar=("MIN", "MAX"),
                    help="longitud de los aleatorios (por defecto 7 12)")
    ap.add_argument("--semilla", type=int, default=0)
    ap.add_argument("--limite", type=int, default=1000)
    ap.add_argument("--ckpt", help="checkpoint del System 1 (alternativa/system1.pt)")
    ap.add_argument("--predicciones", help="archivo JSONL con predicciones del System 1")
    ap.add_argument("--registro", default="correcciones.csv")
    ap.add_argument("--registrar-aciertos", action="store_true", help="guarda también los aciertos (tipo_error=ok)")
    ap.add_argument("--resumen", action="store_true", help="no imprime cada número, solo el resumen")
    a = ap.parse_args()

    s2 = System2(a.limite, a.registro, a.registrar_aciertos)
    ns = numeros_de_entrada(a)

    if a.predicciones:
        with open(a.predicciones) as f:
            preds = [json.loads(l) for l in f if l.strip()]
    elif a.ckpt:
        sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "alternativa"))
        import torch
        from system1 import load_checkpoint, predict_batch, MAX_IN
        m = load_checkpoint(a.ckpt, "cuda" if torch.cuda.is_available() else "cpu")
        largos = [n for n in ns if len(str(n)) > MAX_IN]
        if largos:
            print(f"aviso: {len(largos)} números con más de {MAX_IN} dígitos se omiten (el System 1 no los acepta)",
                  file=sys.stderr)
        preds = predict_batch(m, [n for n in ns if len(str(n)) <= MAX_IN], a.limite)
    else:  # sin System 1: solo verificación exacta
        for r in s2.v.verificar_lote(ns):
            print(r)
        return

    for i in range(0, len(preds), 4096):
        for d in s2.decidir_lote(preds[i:i + 4096]):
            if not a.resumen:
                print(json.dumps(d, ensure_ascii=False))
    total = sum(s2.conteo.values())
    print(json.dumps({"total": total, "aciertos": s2.conteo.get("ok", 0),
                      "errores_por_tipo": {k: v for k, v in sorted(s2.conteo.items()) if k != "ok"},
                      "registro": a.registro}, ensure_ascii=False), file=sys.stderr)


if __name__ == "__main__":
    main()
