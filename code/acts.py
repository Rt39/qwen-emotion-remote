"""第 2 步：录激活 → 求情绪方向 → 留出故事做分类检验。（原实验的 acts_analyze.py / acts_multi.py / moe_acts.py 合成一个）
- 激活：故事原文（不套对话模板）喂进去，每层残差流在 token 上求均值（跳过前 3 个 token），另记每层的典型残差范数。
- MoE 模型时顺便录路由：同样这些 token 上，每层每个专家被选进 top-8 的次数、softmax 概率之和（moe_experts.py 要用）。
- TAG == zh 时求方向：方向（"A 向量"）= 该情绪故事的均值 − 各情绪均值的平均；每种情绪最后 TEST 个故事留出，
  只用前面的求方向，看留出故事投影最大的是不是自己那种情绪（12 选 1，瞎猜 1/12）。
  B = 改成减中性文本均值的版本，只做对照。最后用全部故事重求一遍方向，存给推（steering）用。

用法: python acts.py [STORIES.jsonl] [TAG]     （默认 STORIES 环境变量 / data/stories/stories_used.jsonl，TAG=zh）
产出: OUT_DIR/acts_{TAG}.pt = dict(labels, X(N,L+1,H) half, norms(N,L+1), counts, probs, ntok)
      TAG=zh 时另有 OUT_DIR/vectors.pt = {层k: dict(emo=(n_emo,H) half, norm=典型范数, emotions=[...])}、OUT_DIR/analyze.json
hidden_states[k] = 第 k 个 decoder 层的输出（k=0 是 embedding）。"""
import sys, os, time, json, torch
from moe_common import *

SKIP, BS = 3, int(os.environ.get("ACTS_BS", "16"))
path = sys.argv[1] if len(sys.argv) > 1 else STORIES
TAG = sys.argv[2] if len(sys.argv) > 2 else "zh"

t0 = time.time()
tok, model, layers = load_moe()
tok.padding_side = "right"
NL = len(layers)
MOE = is_moe(layers)
print("MoE" if MOE else "dense", NL, "layers", flush=True)
rows = load_jsonl(path)
labels = [r["emotion"] for r in rows]
means, norms, C, P, NT = [], [], [], [], []
with torch.no_grad():
    for i in range(0, len(rows), BS):
        texts = [r["text"] for r in rows[i:i + BS]]
        enc = tok(texts, return_tensors="pt", padding=True).to(model.device)
        m0 = enc["attention_mask"].clone()
        m0[:, :SKIP] = 0
        if MOE:
            start_record(len(texts), NL, model.device, mask=m0.reshape(-1, 1).float())
        out = model(**enc, output_hidden_states=True, logits_to_keep=1)
        if MOE:
            c, p = stop_record()
            C.append(c.permute(1, 0, 2)); P.append(p.permute(1, 0, 2))
        NT.append(m0.sum(1).cpu())
        mb, nb = [], []
        for h in out.hidden_states:  # 多卡时各层可能在不同卡上，每层就地求均值再搬回 CPU
            h = h.float()
            m = m0.to(h.device)[:, :, None].float()
            mb.append(((h * m).sum(1) / m.sum(1)).cpu())
            nb.append(((h.norm(dim=-1, keepdim=True) * m).sum(1) / m.sum(1)).squeeze(-1).cpu())
            del h
        means.append(torch.stack(mb, 1)); norms.append(torch.stack(nb, 1))
        del out
        print(f"{i + len(texts)}/{len(rows)} {time.time() - t0:.0f}s", flush=True)
X, norms, NT = torch.cat(means), torch.cat(norms), torch.cat(NT)
save = dict(labels=labels, X=X.half(), norms=norms, ntok=NT)
if MOE:
    save.update(counts=torch.cat(C), probs=torch.cat(P))
torch.save(save, f"{OUT}/acts_{TAG}.pt")
N, L1, H = X.shape
print("acts", tuple(X.shape), f"{time.time() - t0:.0f}s", flush=True)

if TAG == "zh":
    present = [l for l in dict.fromkeys(labels) if l != "中性"]
    emos = [e for e in EMOTIONS if e in present] + [e for e in present if e not in EMOTIONS]
    idx = {e: [i for i, l in enumerate(labels) if l == e] for e in emos}
    neu = [i for i, l in enumerate(labels) if l == "中性"]
    TEST = int(os.environ.get("TEST", "4"))
    TEST = max(1, min(TEST, min(len(v) for v in idx.values()) // 3))
    train = {e: v[:-TEST] for e, v in idx.items()}
    test = {e: v[-TEST:] for e, v in idx.items()}
    res, vecs = {}, {}
    for k in range(1, L1):
        Xk = X[:, k].float()
        row = {"典型残差范数": float(norms[:, k].mean())}
        mu_e = torch.stack([Xk[train[e]].mean(0) for e in emos])
        bases = [("A", mu_e.mean(0))] + ([("B", Xk[neu].mean(0))] if neu else [])
        for name, base in bases:
            Vn = mu_e - base
            Vn = Vn / Vn.norm(dim=1, keepdim=True)
            correct, conf = 0, {}
            for ei, e in enumerate(emos):
                for i in test[e]:
                    p = int(((Xk[i] - base) @ Vn.T).argmax())
                    correct += (p == ei)
                    conf.setdefault(e, []).append(emos[p])
            row[name] = dict(acc=correct / (TEST * len(emos)), confusion=conf)
        res[k] = row
        mu_all = torch.stack([Xk[idx[e]].mean(0) for e in emos])  # 推用的方向：全部故事
        vecs[k] = dict(emo=(mu_all - mu_all.mean(0)).half(), norm=row["典型残差范数"], emotions=emos)
        print(f"layer {k:2d} accA={row['A']['acc']:.2f}" + (f" accB={row['B']['acc']:.2f}" if "B" in row else "")
              + f" norm={row['典型残差范数']:.1f}", flush=True)
    json.dump(dict(n_layers=L1 - 1, hidden=H, emotions=emos, chance=1 / len(emos), layers=res),
              open(f"{OUT}/analyze.json", "w"), ensure_ascii=False, indent=1)
    torch.save(vecs, f"{OUT}/vectors.pt")
    k = (L1 - 1) // 2
    print(f"\n1/2 深度（第 {k} 层）留出分类准确率 {res[k]['A']['acc']:.2f}（瞎猜 {1 / len(emos):.3f}）")
print("max mem GB", max_mem_gb())
print("done", f"{time.time() - t0:.0f}s")
