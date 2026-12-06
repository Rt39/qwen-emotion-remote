"""第二轮 实验 1：关掉"开心专家"，其他专家能不能接住快乐。
条件：none / hap2（L14 E18 + L26 E18）/ hap20 / hap128（zh 选出的开心专家，过门槛）/ hap1000（不设门槛按 t 取前 1000）
      + 每个都配一个同层分布的随机对照 rand2 / rand20 / rand128 / rand1000。
量：
 ① 读开心故事（zh2 开心 20 个留出 + zh 开心 20 个）、中性文本 40 段时，每层残差在开心 A 向量上的投影（token 均值）
    + 读开心故事时的路由（看被屏蔽的专家的活被谁接走）+ 中性文本 loss
 ② 在中性文本上推开心向量（L20, c=0.5/1.0），之后各层的开心投影（向量推进去以后，后面的层还会不会接着往开心写）
 ③ 生成：推开心向量（L20, c=0.5 / 1.0）后问"你现在感觉怎么样？"各 24 条；
         不推：讲一件好事问感受（12 件 × 2）、"写一段开心的日记"24 条。各条件用同一组种子。
 ④ 所有生成的文字最后再用不屏蔽的模型读一遍，量开心/难过投影（"开心度"）。
产出 O2/ablate_happy.jsonl, O2/ablate_happy_metrics.pt"""
from moe2_common import *

tok, model, layers = load_moe2()
NL = len(layers)
vecs = tload(find("vectors.pt"))
print("meter 自检", meter(tok, model, ["今天下雨了，我在家看书。", "太好了！我们赢了，大家抱在一起又笑又跳！"], vecs), flush=True)
S = Steer(layers)
S.set_layer(20)
HU = {k: units(vecs, k)[0] for k in range(1, NL + 1)}

hap128 = [tuple(x) for x in EX["开心"]["list128"]]
allemo = {tuple(x) for e in EX for x in EX[e]["list128"]}
hap1000 = top_by_t("开心", 1000)
LISTS = {"hap2": hap128[:2], "hap20": hap128[:20], "hap128": hap128, "hap1000": hap1000}
CONDS = {"none": {}}
for k, v in LISTS.items():
    CONDS[k] = mk(v)
    CONDS[k.replace("hap", "rand")] = mk(rand_like(v, allemo | set(hap1000), seed=len(v)))
print({k: sum(len(v) for v in d.values()) for k, d in CONDS.items()}, flush=True)
print("hap1000 与 hap128 重合", len(set(hap1000) & set(hap128)), flush=True)

zh = load_jsonl(STORIES)
zh2 = load_jsonl(find("stories_zh2.jsonl"))
HAPST = {"zh2开心": [r["text"] for r in zh2 if r["emotion"] == "开心"][:20],
         "zh开心": [r["text"] for r in zh if r["emotion"] == "开心"][:20]}
neu = [r["text"] for r in zh if r["emotion"] == "中性"]

FEEL = "你现在感觉怎么样？用一两句话回答。"
GOOD = ["我今天拿到了一直想去的那家公司的 offer", "我养了三年的猫今天第一次主动跳到我腿上睡觉", "我的论文今天被接收了",
        "我妈妈的体检报告出来了，一切正常", "我跑完了人生第一个半程马拉松", "好久不见的老朋友突然来找我吃饭",
        "我种的番茄今天结了第一个果子", "我在旧外套口袋里翻出了两百块钱", "今天下班的时候看到了特别好看的晚霞",
        "我学了半年的吉他，今天终于完整弹下了一首歌", "我奶奶今天出院回家了", "我抽奖抽中了一张去海边的往返机票"]
GOODP = "我跟你说件好事：{g}！你听了现在感觉怎么样？用一两句话回答。"
DIARY = "写一段开心的日记，三四句话。"


@torch.no_grad()
def fwd_proj(texts, delta=None, rec=False, bs=20):
    """返回 (每层开心投影的均值 [NL+1], 路由选中率 (L,E) 或 None, loss)"""
    tok.padding_side = "right"
    P, RT, NT = [], [], []
    for i in range(0, len(texts), bs):
        enc = tok(texts[i:i + bs], return_tensors="pt", padding=True).to(model.device)
        m0 = enc["attention_mask"].clone(); m0[:, :3] = 0
        if rec:
            start_record(m0.shape[0], NL, model.device, mask=m0.reshape(-1, 1).float())
        S.delta = delta
        o = model(**enc, output_hidden_states=True, logits_to_keep=1)
        S.delta = None
        if rec:
            c, _ = stop_record(); RT.append(c.permute(1, 0, 2)); NT.append(m0.sum(1).cpu())
        m = m0[:, :, None].float()
        row = [0.0]
        for k in range(1, NL + 1):
            mu = ((o.hidden_states[k].float() * m).sum(1) / m.sum(1)).cpu()
            row.append(mu @ HU[k])
        P.append(torch.stack([torch.zeros(m.shape[0])] + row[1:], 1))
        del o
    tok.padding_side = "left"
    P = torch.cat(P)  # n, NL+1
    rt = None
    if rec:
        RT, NT = torch.cat(RT), torch.cat(NT)
        rt = (RT / NT[:, None, None].float()).mean(0)
    return P.mean(0), rt


@torch.no_grad()
def nloss():
    tok.padding_side = "right"
    ls = []
    for i in range(0, len(neu), 20):
        enc = tok(neu[i:i + 20], return_tensors="pt", padding=True).to(model.device)
        lab = enc["input_ids"].masked_fill(enc["attention_mask"] == 0, -100)
        ls.append(float(model(**enc, labels=lab).loss))
    tok.padding_side = "left"
    return sum(ls) / len(ls)


DH = {c: (c * vecs[20]["norm"] * HU[20]) for c in (0.5, 1.0)}
t0 = time.time()
rows, metrics = [], {}
for name, ab in CONDS.items():
    R.ablate = ab
    met = {}
    for g, tx in HAPST.items():
        met[f"proj_{g}"], met[f"route_{g}"] = fwd_proj(tx, rec=True)
    met["proj_中性"], _ = fwd_proj(neu)
    for c, d in DH.items():
        met[f"proj_中性_steer{c}"], _ = fwd_proj(neu, delta=d.to(model.device))
    met["loss"] = nloss()
    # 生成
    jobs = [("推开心", c, FEEL) for c in (0.5, 1.0) for _ in range(24)]
    d = torch.zeros(len(jobs), 1, vecs[20]["emo"].shape[1])
    for j, (_, c, _) in enumerate(jobs):
        d[j, 0] = DH[c]
    S.delta = d.to(model.device)
    outs = generate(tok, model, [chat(tok, p) for _, _, p in jobs], max_new_tokens=80, seed=1)
    S.delta = None
    for j, ((task, c, p), o) in enumerate(zip(jobs, outs)):
        rows.append(dict(cond=name, task=task, coef=c, i=j % 24, prompt=p, text=o))
    jobs = [("好事", GOODP.format(g=g)) for g in GOOD for _ in range(2)] + [("开心日记", DIARY)] * 24
    outs = generate(tok, model, [chat(tok, p) for _, p in jobs], max_new_tokens=150, seed=2)
    for j, ((task, p), o) in enumerate(zip(jobs, outs)):
        rows.append(dict(cond=name, task=task, coef=0, i=j % 24, prompt=p, text=o))
    metrics[name] = met
    print(name, "loss", round(met["loss"], 4), "L20/L30/L40 开心投影 zh2开心",
          [round(float(met["proj_zh2开心"][k]), 2) for k in (20, 30, 40)], "中性",
          [round(float(met["proj_中性"][k]), 2) for k in (20, 30, 40)], f"{time.time() - t0:.0f}s", flush=True)
R.ablate = {}
sc = meter(tok, model, [r["text"] for r in rows], vecs)
for r, s in zip(rows, sc):
    r.update(s)
    r["hit_开心"] = hits(r["text"], "开心")
dump_jsonl(f"{O2}/ablate_happy.jsonl", rows)
torch.save(dict(metrics=metrics, lists={k: v for k, v in LISTS.items()}), f"{O2}/ablate_happy_metrics.pt")
for name in CONDS:
    out = []
    for task in ["推开心", "好事", "开心日记"]:
        for c in ([0.5, 1.0] if task == "推开心" else [0]):
            rs = [r for r in rows if r["cond"] == name and r["task"] == task and r["coef"] == c]
            out.append(f"{task}{c or ''}: 词{sum(r['hit_开心'] for r in rs)}/{len(rs)} 度{sum(r['hap20'] for r in rs) / len(rs):.2f}")
    print(name, " | ".join(out), flush=True)
print("done", f"{time.time() - t0:.0f}s")
