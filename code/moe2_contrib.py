"""第二轮 实验 2 + 4：每个专家往情绪方向上写了多少；每个专家自己的"局部开心方向"。
第 1 遍：读全部故事，取第 40 层输出（final norm 之前）的 token 均值，算最后一层的情绪方向 A_fin（情绪均值 − 12 情绪总均值）。
第 2 遍：读故事时，对每层每个专家，把它写进残差的东西（专家输出 × 路由权重）投到
   ① 它写进去的那一层的情绪方向上（vectors.pt 的第 l+1 层；第 40 层用 A_fin）—— Cloc
   ② 最后一层的情绪方向 A_fin 上 —— Cfin
  按故事累加（token 均值，跳过前 3 个 token）。同时记每层的注意力、共享专家、路由专家合计、embedding 的投影，
  用来核对"各部分加起来 = 最后一层残差在情绪方向上的投影"。
  另外按情绪分组累加每个专家的输出向量（只 zh 故事），算局部方向。
产出 O2/contrib.pt"""
from moe2_common import *

tok, model, layers = load_moe2()
tok.padding_side = "right"
NL = len(layers)
H = model.config.get_text_config().hidden_size
vecs = tload(find("vectors.pt"))
zh = load_jsonl(STORIES)
zh2 = load_jsonl(find("stories_zh2.jsonl"))
texts = [r["text"] for r in zh] + [r["text"] for r in zh2]
labels = [r["emotion"] for r in zh] + ["zh2:" + r["emotion"] for r in zh2]
GN = EMOTIONS + ["中性"]
grp = [GN.index(l) if l in GN else -1 for l in labels]
BS = 10
dev = model.device

cap_out = {}


def mk_hook(i):
    def h(mod, inp, out):
        cap_out[i] = out[0] if isinstance(out, tuple) else out
    return h


def mk_mlp_hook(i):
    def h(mod, inp, out):
        cap_out[("mlp", i)] = out[0] if isinstance(out, tuple) else out
    return h


emb = model.get_input_embeddings()
hooks = [layers[i].register_forward_hook(mk_hook(i)) for i in range(NL)]
hooks.append(emb.register_forward_hook(mk_hook(-1)))

# 第 1 遍
t0 = time.time()
FIN = []
with torch.no_grad():
    for i in range(0, len(texts), BS):
        enc = tok(texts[i:i + BS], return_tensors="pt", padding=True).to(dev)
        m = enc["attention_mask"].clone(); m[:, :3] = 0; m = m[:, :, None].float()
        model(**enc, logits_to_keep=1)
        FIN.append(((cap_out[NL - 1].float() * m).sum(1) / m.sum(1)).cpu())
        cap_out.clear()
FIN = torch.cat(FIN)
iz = [j for j, l in enumerate(labels) if l in EMOTIONS]
grand = FIN[iz].mean(0)
A_fin = torch.stack([FIN[[j for j, l in enumerate(labels) if l == e]].mean(0) - grand for e in EMOTIONS])
U_fin = A_fin / A_fin.norm(dim=1, keepdim=True)
u40 = units(vecs, 40)
print("pass1", f"{time.time() - t0:.0f}s", "A_fin 范数", [round(float(x), 2) for x in A_fin.norm(dim=1)],
      "和 vectors[40] 的余弦", [round(float(x), 3) for x in (U_fin * u40).sum(1)], flush=True)

Uloc = torch.stack([units(vecs, l + 1) if l + 1 < NL else U_fin for l in range(NL)]).to(dev)  # L,12,H
CAP.Uloc, CAP.Ufin = Uloc, U_fin.to(dev)
CAP.S = torch.zeros(NL, E_N, len(GN), H, device=dev)
CAP.N = torch.zeros(NL, E_N, len(GN), device=dev)
hooks += [layers[i].mlp.register_forward_hook(mk_mlp_hook(i)) for i in range(NL)]

Cloc, Cfin, COMP, NT = [], [], [], []
with torch.no_grad():
    for i in range(0, len(texts), BS):
        enc = tok(texts[i:i + BS], return_tensors="pt", padding=True).to(dev)
        B, T = enc["input_ids"].shape
        m0 = enc["attention_mask"].clone(); m0[:, :3] = 0
        CAP.tokb = torch.arange(B, device=dev).repeat_interleave(T)
        CAP.tokw = m0.reshape(-1).float()
        CAP.grp = torch.tensor(grp[i:i + B], device=dev).repeat_interleave(T)
        CAP.Cloc = torch.zeros(NL, E_N, B, 12, device=dev)
        CAP.Cfin = torch.zeros(NL, E_N, B, 12, device=dev)
        CAP.routed = {}
        CAP.on = True
        model(**enc, logits_to_keep=1)
        CAP.on = False
        m = m0[:, :, None].float()
        nt = m.sum(1)  # B,1

        def pr(x, Uk):
            return (((x.float() * m).sum(1) / nt) @ Uk.T).cpu()  # B,12

        comp = torch.zeros(B, NL, 4, 2, 12)  # [attn, shared, routed, total_layer] × [loc, fin]
        prev = cap_out[-1]
        emb_fin = pr(prev, CAP.Ufin)
        for l in range(NL):
            out = cap_out[l]
            mlp = cap_out[("mlp", l)]
            routed = CAP.routed[l].view(B, T, -1)
            attn = out.float() - prev.float() - mlp.float()
            shared = mlp.float() - routed.float()
            for ci, x in enumerate([attn, shared, routed, out.float() - prev.float()]):
                comp[:, l, ci, 0] = pr(x, Uloc[l])
                comp[:, l, ci, 1] = pr(x, CAP.Ufin)
            prev = out
        fin_proj = pr(cap_out[NL - 1], CAP.Ufin)
        COMP.append(dict(comp=comp, emb_fin=emb_fin, fin_proj=fin_proj))
        Cloc.append((CAP.Cloc / nt.view(1, 1, B, 1)).permute(2, 0, 1, 3).cpu())  # B,L,E,12
        Cfin.append((CAP.Cfin / nt.view(1, 1, B, 1)).permute(2, 0, 1, 3).cpu())
        cap_out.clear()
        print(i, f"{time.time() - t0:.0f}s", flush=True)
for h in hooks:
    h.remove()
Cloc, Cfin = torch.cat(Cloc), torch.cat(Cfin)
comp = torch.cat([c["comp"] for c in COMP]); emb_fin = torch.cat([c["emb_fin"] for c in COMP]); fin_proj = torch.cat([c["fin_proj"] for c in COMP])

# 实验 4：局部方向
S_, N_ = CAP.S, CAP.N
loc = {}
for e in ["开心", "难过", "愤怒", "害怕"]:
    ei = EMOTIONS.index(e)
    oth = [GN.index(x) for x in EMOTIONS if x != e]
    ne = N_[:, :, ei]
    no = N_[:, :, oth].sum(-1)
    me = S_[:, :, ei] / ne[..., None].clamp(min=1)
    mo = S_[:, :, oth].sum(2) / no[..., None].clamp(min=1)
    d = me - mo  # L,E,H
    dn = d / d.norm(dim=-1, keepdim=True).clamp(min=1e-8)
    cos_loc = torch.einsum("leh,lh->le", dn, Uloc[:, ei])
    cos_fin = dn @ CAP.Ufin[ei]
    cos_all_loc = torch.einsum("leh,lkh->lek", dn, Uloc)  # 和 12 个情绪方向
    # 专家"平时写的方向"（所有 token 的平均输出）和情绪方向的余弦，作为基线
    mall = S_.sum(2) / N_.sum(2)[..., None].clamp(min=1)
    cos_mean = torch.einsum("leh,lh->le", mall / mall.norm(dim=-1, keepdim=True).clamp(min=1e-8), Uloc[:, ei])
    loc[e] = dict(n_e=ne.cpu(), n_o=no.cpu(), cos_loc=cos_loc.cpu(), cos_fin=cos_fin.cpu(), cos_all_loc=cos_all_loc.cpu(),
                  cos_mean=cos_mean.cpu(), dnorm=d.norm(dim=-1).cpu())
    # 把 E18 两个专家的局部方向存下来
    if e == "开心":
        loc[e]["vec_E18"] = {(13, 18): d[13, 18].cpu(), (25, 18): d[25, 18].cpu()}
torch.save(dict(labels=labels, Cloc=Cloc, Cfin=Cfin, comp=comp, emb_fin=emb_fin, fin_proj=fin_proj,
                A_fin=A_fin, U_fin=U_fin, loc=loc), f"{O2}/contrib.pt")
print("done", f"{time.time() - t0:.0f}s", "max mem GB", max_mem_gb())
