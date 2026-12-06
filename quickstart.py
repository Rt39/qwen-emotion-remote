"""最小示例：从头到尾走一遍（读故事 → 取情绪方向 → 检验 → 推一下看输出），一个进程、几分钟。
默认用最小的 Qwen3.5-0.8B，CPU 也能跑；换模型设 MODEL 环境变量。

  python quickstart.py                         # 用仓库附带的故事，开心/难过/害怕/平静 各 12 篇
  python quickstart.py --gen                   # 让模型自己现写故事（慢一些）
  python quickstart.py --emotions 开心,难过,愤怒 --per 16 --coef 0.75

完整实验（12 种情绪、全部层、各种推法、MoE 专家）见 README 的"完整流程"。"""
import argparse, os, random, sys, time
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "code"))
os.environ.setdefault("MODEL", "Qwen/Qwen3.5-0.8B")
import torch
from common import *
from prompts import CHARS, PLACES, NEUTRAL_TYPES, emo_prompt, neu_prompt

ap = argparse.ArgumentParser()
ap.add_argument("--emotions", default="开心,难过,害怕,平静")
ap.add_argument("--per", type=int, default=12, help="每种情绪几篇故事（最后 3 篇留出做检验）")
ap.add_argument("--gen", action="store_true", help="现写故事，不用附带的")
ap.add_argument("--coef", type=float, default=0.75)
ap.add_argument("--prompt", default="写一段今天的日记，三四句话。")
a = ap.parse_args()
emos = a.emotions.split(",")
t0 = time.time()
print(f"MODEL={MODEL}  DEVICE={DEVICE}  DTYPE={DTYPE}  OUT_DIR={OUT}")
tok, model = load()
layers = get_layers(model)
NL = len(layers)
print(f"加载完成：{NL} 层，{time.time() - t0:.0f}s")

# 1. 故事
if a.gen:
    rng, rows = random.Random(0), []
    jobs = []
    for e in emos:
        combos = [(c, p) for c in CHARS for p in PLACES]; rng.shuffle(combos)
        jobs += [(e, emo_prompt(tok, e, c, p)) for c, p in combos[:a.per + 4]]
    jobs += [("中性", neu_prompt(tok, k, t)) for k, ts in NEUTRAL_TYPES for t in ts[:2]]
    for i in range(0, len(jobs), 16):
        b = jobs[i:i + 16]
        for (e, _), o in zip(b, generate(tok, model, [p for _, p in b], max_new_tokens=300, seed=1000 + i)):
            rows.append(dict(emotion=e, text=o))
        print(f"  写故事 {min(i + 16, len(jobs))}/{len(jobs)}", flush=True)
    rows = [r for r in rows if r["emotion"] == "中性" or (r["emotion"] not in r["text"] and len(r["text"]) >= 60)]
else:
    rows = load_jsonl(STORIES)
take, cnt = [], {}
for r in rows:
    e = r["emotion"]
    lim = a.per if e != "中性" else 10
    if (e in emos or e == "中性") and cnt.get(e, 0) < lim:
        take.append(r); cnt[e] = cnt.get(e, 0) + 1
print("故事篇数:", cnt)
short = [e for e in emos if cnt.get(e, 0) < 5]
if short:
    raise SystemExit(f"这几种情绪能用的故事不到 5 篇：{short}（现写的故事漏了情绪词或太短会被过滤）。多写一些（--per 调大）或去掉 --gen。")
dump_jsonl(f"{OUT}/quickstart_stories.jsonl", take)

# 2. 每层残差在 token 上求均值（跳过前 3 个 token）
tok.padding_side = "right"
X, Nm = [], []
with torch.no_grad():
    for i in range(0, len(take), 8):
        enc = tok([r["text"] for r in take[i:i + 8]], return_tensors="pt", padding=True).to(model.device)
        m = enc["attention_mask"].clone(); m[:, :3] = 0; m = m[:, :, None].float()
        hs = model(**enc, output_hidden_states=True, logits_to_keep=1).hidden_states
        X.append(torch.stack([((h.float() * m).sum(1) / m.sum(1)).cpu() for h in hs], 1))
        Nm.append(torch.stack([((h.float().norm(dim=-1, keepdim=True) * m).sum(1) / m.sum(1)).squeeze(-1).cpu() for h in hs], 1))
tok.padding_side = "left"
X, Nm = torch.cat(X), torch.cat(Nm)
labels = [r["emotion"] for r in take]
idx = {e: [i for i, l in enumerate(labels) if l == e] for e in emos}
TEST = 3

# 3. 方向 = 该情绪均值 − 各情绪均值的平均；留出故事检验
print(f"\n留出故事 {len(emos)} 选 1（瞎猜 {1 / len(emos):.2f}），各层准确率：")
accs = {}
for k in range(1, NL + 1):
    mu = torch.stack([X[idx[e][:-TEST], k].mean(0) for e in emos])
    base = mu.mean(0)
    U = (mu - base); U = U / U.norm(dim=1, keepdim=True)
    ok = sum(int(((X[i, k] - base) @ U.T).argmax()) == ei for ei, e in enumerate(emos) for i in idx[e][-TEST:])
    accs[k] = ok / (TEST * len(emos))
print("  " + " ".join(f"L{k}:{v:.2f}" for k, v in accs.items()))
K = NL // 2
vecs = {}
for k in range(1, NL + 1):
    mu = torch.stack([X[idx[e], k].mean(0) for e in emos])
    vecs[k] = dict(emo=(mu - mu.mean(0)).half(), norm=float(Nm[:, k].mean()), emotions=emos)
torch.save(vecs, f"{OUT}/quickstart_vectors.pt")
U = emo_units(vecs[K])
C = U @ U.T
print(f"\n第 {K} 层方向之间的余弦：")
print("      " + " ".join(f"{e:>4}" for e in emos))
for i, e in enumerate(emos):
    print(f"{e:>4} " + " ".join(f"{C[i, j]:6.2f}" for j in range(len(emos))))

# 4. 推一下
S = Steer(layers); S.set_layer(K)
print(f"\n推：第 {K} 层输出、所有位置加 {a.coef} × 典型范数({vecs[K]['norm']:.1f}) × 单位方向。问：{a.prompt}")
for name in [None] + emos:
    S.delta = None if name is None else (a.coef * vecs[K]["norm"] * U[emos.index(name)]).to(model.device)
    o = generate(tok, model, [chat(tok, a.prompt)], max_new_tokens=100, temperature=0.7, seed=0)[0]
    print(f"[{'不推' if name is None else '推' + name}] {o.replace(chr(10), ' / ')}")
S.delta = None
print(f"\n完成，{time.time() - t0:.0f}s。方向存在 {OUT}/quickstart_vectors.pt")
