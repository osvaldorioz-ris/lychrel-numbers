"""System 1 para invertir-y-sumar: un codificador estilo mmBERT (arquitectura
ModernBERT de Hugging Face) que, mirando solo los dígitos de n, predice de un
golpe (una pasada hacia adelante, sin iterar):
  * cabeza CLS  -> clase 0 = candidato Lychrel, clase k = palíndromo en k iteraciones
El palíndromo ya no lo predice el System 1: lo calcula el System 2 (exacto).
(Con P > 0 se conserva la cabeza MLM vieja, solo para cargar checkpoints anteriores.)
Nunca ejecuta el algoritmo de invertir y sumar."""
import torch
import torch.nn as nn
from transformers import ModernBertConfig, ModernBertModel

PAD, CLS, SEP, MASK, NONE = 0, 1, 2, 3, 4
DIGIT0 = 5                      # tokens 5..14 = '0'..'9'
VOCAB = 15
MAX_IN = 12                     # dígitos máximos de entrada (hasta 999,999,999,999)
P = 0                           # casillas [MASK] para el palíndromo. 0 = sin cabeza de palíndromo
                                # (modelo actual). Los checkpoints viejos usaban 36 o 48.
N_CLASSES = 66                  # 0 = Lychrel, 1..64 iteraciones, 65 = ">64 (fuera de rango)"
IGNORE = -100                   # objetivo ignorado por cross_entropy


def seq_len(p=P):
    return 1 + MAX_IN + 1 + p


def encode(n: int, p: int = P):
    d = [DIGIT0 + int(c) for c in str(n)]
    if len(d) > MAX_IN:
        raise ValueError(f"{n} tiene {len(d)} dígitos; el System 1 acepta hasta {MAX_IN}")
    ids = [CLS] + d + [SEP] + [MASK] * p
    att = [1] * len(ids)
    S = seq_len(p)
    ids += [PAD] * (S - len(ids)); att += [0] * (S - len(att))
    mask_start = 2 + len(d)
    return ids, att, mask_start


def target_digits(pal: str, lychrel: bool = False, p: int = P):
    """Palíndromo alineado a la derecha en p casillas; el resto NONE.
    Lychrel -> todo NONE. Palíndromo más largo que p -> todo IGNORE (no se entrena)."""
    if lychrel or not pal:
        return [NONE] * p
    if len(pal) > p:
        return [IGNORE] * p
    t = [NONE] * p
    t[p - len(pal):] = [DIGIT0 + int(c) for c in pal]
    return t


def decode_digits(tok_ids):
    s = "".join(str(t - DIGIT0) for t in tok_ids if t >= DIGIT0)
    return s.lstrip("0") or ("0" if s else "")


class System1(nn.Module):
    def __init__(self, hidden=256, layers=6, heads=4, inter=512, pretrained=None, load_weights=True, P=P):
        super().__init__()
        self.P = P
        self.register_buffer("id_map", None, persistent=False)
        if pretrained:                       # p. ej. "jhu-clsp/mmBERT-small"
            self._init_pretrained(pretrained, load_weights)
            hidden = self.backbone.config.hidden_size
        else:
            self._init_scratch(hidden, layers, heads, inter)
        self.cls_head = nn.Sequential(nn.Linear(hidden, hidden), nn.GELU(), nn.Linear(hidden, N_CLASSES))
        if self.P > 0:
            self.mlm_head = nn.Sequential(nn.Linear(hidden, hidden), nn.GELU(), nn.LayerNorm(hidden), nn.Linear(hidden, VOCAB))

    def _init_pretrained(self, name, load_weights):
        """Usa el backbone y el tokenizador de mmBERT. Nuestros 15 tokens internos
        se traducen a los ids del tokenizador de mmBERT (dígitos sueltos, [CLS],
        [SEP], [MASK], [PAD]), así se aprovechan sus embeddings preentrenados."""
        from transformers import AutoConfig, AutoModel, AutoTokenizer
        tok = AutoTokenizer.from_pretrained(name)
        if load_weights:
            self.backbone = AutoModel.from_pretrained(name)
        else:
            self.backbone = AutoModel.from_config(AutoConfig.from_pretrained(name))
        def single(text):
            # Tokenizadores tipo SentencePiece (mmBERT/Gemma) anteponen un "▁":
            # buscamos el token directo y, si no existe, quitamos ese prefijo.
            tid = tok.convert_tokens_to_ids(text)
            if tid is not None and tid != tok.unk_token_id:
                return tid
            ids = tok.encode(text, add_special_tokens=False)
            pre = tok.encode("", add_special_tokens=False) or []
            space = tok.convert_tokens_to_ids("\u2581")
            ids = [i for i in ids if i not in pre and i != space]
            assert len(ids) == 1, f"'{text}' no es un solo token en {name}: {ids}"
            return ids[0]
        m = [0] * VOCAB
        m[PAD], m[CLS], m[SEP], m[MASK] = tok.pad_token_id, tok.cls_token_id, tok.sep_token_id, tok.mask_token_id
        if m[CLS] is None: m[CLS] = tok.bos_token_id
        if m[SEP] is None: m[SEP] = tok.eos_token_id
        m[NONE] = single("_")
        for d in range(10):
            m[DIGIT0 + d] = single(str(d))
        assert None not in m, f"faltan tokens especiales en {name}: {m}"
        self.id_map = torch.tensor(m)

    def _init_scratch(self, hidden, layers, heads, inter):
        self.cfg = ModernBertConfig(
            vocab_size=VOCAB, hidden_size=hidden, intermediate_size=inter,
            num_hidden_layers=layers, num_attention_heads=heads,
            max_position_embeddings=max(128, seq_len(self.P)), local_attention=128,
            pad_token_id=PAD, cls_token_id=CLS, sep_token_id=SEP, bos_token_id=CLS, eos_token_id=SEP)
        self.cfg._attn_implementation = "sdpa"
        self.backbone = ModernBertModel(self.cfg)

    def forward(self, ids, att, mask_start):
        """Devuelve (logits de clase, logits del palíndromo o None si P == 0)."""
        ids, att, mask_start = ids.long(), att.long(), mask_start.long()
        if self.P == 0 and ids.size(1) > seq_len(0):
            # Datos generados con casillas [MASK] (dataset.pt de la versión anterior):
            # se recortan y las [MASK] pasan a PAD, así no hace falta regenerar.
            ids, att = ids[:, :seq_len(0)].clone(), att[:, :seq_len(0)].clone()
            m = ids == MASK; ids[m] = PAD; att[m] = 0
        bids = self.id_map[ids] if self.id_map is not None else ids
        h = self.backbone(input_ids=bids, attention_mask=att).last_hidden_state
        cls_logits = self.cls_head(h[:, 0])
        if self.P == 0:
            return cls_logits, None
        idx = mask_start[:, None] + torch.arange(self.P, device=ids.device)[None]
        slots = torch.gather(h, 1, idx[..., None].expand(-1, -1, h.size(-1)))
        return cls_logits, self.mlm_head(slots)


@torch.no_grad()
def predict_batch(model, ns, limit: int = 1000, bs: int = 512):
    """Intuición del System 1 para una lista de números (una pasada por lote).
    `limit` puede bajarse al consultar: se suma la probabilidad de llegar a
    palíndromo en <= limit iteraciones."""
    model.eval()
    dev = next(model.parameters()).device
    out = []
    for i in range(0, len(ns), bs):
        chunk = ns[i:i + bs]
        enc = [encode(n, model.P) for n in chunk]
        T = lambda j: torch.tensor([e[j] for e in enc], device=dev)
        cl, dl = model(T(0), T(1), T(2))
        probs = cl.float().softmax(-1).cpu()
        digs = dl.float().argmax(-1).cpu() if dl is not None else [None] * len(chunk)
        for n, p, d in zip(chunk, probs, digs):
            # clase 65 (">64") cuenta como "llega" solo si el límite es mayor a 64
            p_reach = p[1:min(limit, 64) + 1].sum().item() + (p[65].item() if limit > 64 else 0.0)
            k = int(p[1:].argmax()) + 1
            lychrel = p_reach < 0.5
            r = {"n": n, "candidato_lychrel": lychrel, "p_llega": round(p_reach, 4),
                 "iteraciones": None if lychrel else k}
            if d is not None:                     # solo checkpoints viejos con cabeza de palíndromo
                r["palindromo"] = None if lychrel else decode_digits(d.tolist())
            out.append(r)
    return out


def predict(model, n: int, limit: int = 1000):
    return predict_batch(model, [n], limit)[0]


def load_checkpoint(path, device="cpu"):
    ck = torch.load(path, map_location=device)
    a = ck["args"]
    p = a.get("P", 36)              # checkpoints viejos usaban 36 casillas
    if a.get("pretrained"):
        m = System1(pretrained=a["pretrained"], load_weights=False, P=p)
    else:
        h = a["hidden"]; m = System1(hidden=h, layers=a["layers"], heads=h // 64, inter=2 * h, P=p)
    m.load_state_dict(ck["state"])
    return m.to(device)
