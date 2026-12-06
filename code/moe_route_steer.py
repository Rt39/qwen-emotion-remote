"""实验 3：推情绪向量时，路由会不会往"情绪专家"那边偏。另附：情绪专家最常接哪些 token。
A. 40 段中性文本（稠密家族同一批里的中性），在 layers[K-1] 输出上所有位置加 c × 范数 × 单位 A 向量（和实验 1 同样推法），
   方向 难过/开心/愤怒/害怕，c = 0 / 0.25 / 0.5 / 1.0，K = 20（1/2 深度）和 10（1/4 深度）。
   录每层每个专家的 top-8 选中率（跳过前 3 个 token）。只有 K 之后的层会被推影响。
B. 在 zh 故事上，看每种情绪前 10 名专家（zh 选出来的）分别最常被哪些 token 选中。
产出: route_steer.pt, expert_tokens.json"""
import json, time, collections, torch
from moe_common import *

SKIP, BS = 3, 20
tok, model, layers = load_moe()
tok.padding_side = "right"
NL = len(layers)
vecs = tload(find("vectors.pt"))
EX = json.load(open(find("experts.json"), encoding="utf-8"))
S = Steer(layers)
rows = load_jsonl(STORIES)
neu = [r["text"] for r in rows if r["emotion"] == "中性"]
DIRS, CS, KS = ["难过", "开心", "愤怒", "害怕"], [0.25, 0.5, 1.0], [20, 10]


@torch.no_grad()
def route(texts, delta=None):
    C, NT = [], []
    for i in range(0, len(texts), BS):
        enc = tok(texts[i:i + BS], return_tensors="pt", padding=True).to(model.device)
        m0 = enc["attention_mask"].clone(); m0[:, :SKIP] = 0
        start_record(m0.shape[0], NL, model.device, mask=m0.reshape(-1, 1).float())
        S.delta = delta
        model(**enc, logits_to_keep=1)
        S.delta = None
        c, _ = stop_record()
        C.append(c.permute(1, 0, 2)); NT.append(m0.sum(1).cpu())
    C, NT = torch.cat(C), torch.cat(NT)
    return (C / NT[:, None, None].float()).mean(0)  # L, E 平均选中率


t0 = time.time()
out = {"base": route(neu)}
for K in KS:
    S.set_layer(K)
    U = vecs[K]["emo"].float(); U = U / U.norm(dim=1, keepdim=True)
    for e in DIRS:
        for c in CS:
            d = (c * vecs[K]["norm"] * U[EMOTIONS.index(e)]).to(model.device)
            out[(K, e, c)] = route(neu, d)
            print(K, e, c, f"{time.time() - t0:.0f}s", flush=True)
torch.save(out, f"{OUT}/route_steer.pt")

# B. token 级
watch = {e: [tuple(x) for x in EX["emotions"][e]["list128"][:10]] for e in DIRS}
need = sorted({l for e in watch for l, x in watch[e]})
cap = {}
hs = []
for l in need:
    def mk(l):
        def h(mod, inp, o):
            cap[l] = o[2].detach()
        return h
    hs.append(layers[l].mlp.gate.register_forward_hook(mk(l)))
tot = collections.Counter()
hitc = {(e, l, x): collections.Counter() for e in watch for l, x in watch[e]}
with torch.no_grad():
    emo_rows = [r for r in rows if r["emotion"] in DIRS]
    for i in range(0, len(emo_rows), BS):
        enc = tok([r["text"] for r in emo_rows[i:i + BS]], return_tensors="pt", padding=True).to(model.device)
        model(**enc, logits_to_keep=1)
        ids = enc["input_ids"].reshape(-1).tolist()
        am = enc["attention_mask"].reshape(-1).tolist()
        strs = tok.convert_ids_to_tokens(ids)
        strs = [tok.convert_tokens_to_string([s]) for s in strs]
        for j, (s, a) in enumerate(zip(strs, am)):
            if a:
                tot[s] += 1
        for (e, l, x), cnt in hitc.items():
            sel = (cap[l] == x).any(-1).reshape(-1).tolist()
            for j, (s, a, z) in enumerate(zip(strs, am, sel)):
                if a and z:
                    cnt[s] += 1
for h in hs:
    h.remove()
res = {}
for (e, l, x), cnt in hitc.items():
    n = sum(cnt.values())
    top = [(s, c, round(c / tot[s], 2)) for s, c in cnt.most_common(12)]
    res[f"{e} L{l + 1} E{x}"] = dict(n_tokens=n, top=top)
    print(e, f"L{l + 1} E{x}", n, " ".join(f"{s!r}:{c}({p})" for s, c, p in top[:8]))
json.dump(res, open(f"{OUT}/expert_tokens.json", "w"), ensure_ascii=False, indent=1)
print("done", f"{time.time() - t0:.0f}s")
