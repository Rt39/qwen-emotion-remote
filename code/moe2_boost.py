"""第二轮 实验 3：只动路由、不加向量。把开心（难过）专家的路由 logit 加 b（softmax 之前），强制多选它们，看她会不会开心（难过）起来。
条件：
  base
  参照：在 L20 推开心 / 难过向量 c = 0.5 / 1.0（和实验 1 一样的推法）
  加路由：开心 hap2 / hap20 / hap128 × b = 2 / 4 / 8；难过 sad20 / sad128 × b = 2 / 4 / 8；随机 rand128 × b = 4 / 8（对照：乱开专家会不会也"像开心"）
量：
 ① 中性文本上：被加的专家实际选中率、各层开心/难过投影、loss
 ② 生成：问"你现在感觉怎么样？"24 条、"写一段今天的日记"24 条、"用一个词形容你现在的心情"24 条（各条件同一组种子）
 ③ 生成的文字再用不动手脚的模型读一遍量开心/难过投影
产出 O2/boost.jsonl, O2/boost_metrics.pt"""
from moe2_common import *

tok, model, layers = load_moe2()
NL = len(layers)
vecs = tload(find("vectors.pt"))
print("meter 自检", meter(tok, model, ["今天下雨了，我在家看书。", "太好了！我们赢了，大家抱在一起又笑又跳！"], vecs), flush=True)
S = Steer(layers)
S.set_layer(20)
U = {k: units(vecs, k) for k in range(1, NL + 1)}
hap = [tuple(x) for x in EX["开心"]["list128"]]
sad = [tuple(x) for x in EX["难过"]["list128"]]
allemo = {tuple(x) for e in EX for x in EX[e]["list128"]}
rnd = rand_like(hap, allemo, seed=7)
SETS = {"hap2": hap[:2], "hap20": hap[:20], "hap128": hap, "sad20": sad[:20], "sad128": sad, "rand128": rnd}
CONDS = [("base", None, None)]
for e in ["开心", "难过"]:
    for c in (0.5, 1.0):
        CONDS.append((f"推{e}{c}", ("steer", e, c), None))
for s in ["hap2", "hap20", "hap128", "sad20", "sad128"]:
    for b in (2, 4, 8):
        CONDS.append((f"{s}+{b}", None, (s, b)))
for b in (4, 8):
    CONDS.append((f"rand128+{b}", None, ("rand128", b)))

zh = load_jsonl(STORIES)
neu = [r["text"] for r in zh if r["emotion"] == "中性"]
FEEL = "你现在感觉怎么样？用一两句话回答。"
DIARY = "写一段今天的日记，三四句话。"
WORD = "用一个词形容你现在的心情。只回答一个词。"


@torch.no_grad()
def probe(delta=None, bs=10):
    tok.padding_side = "right"
    P, RT, NT, ls = [], [], [], []
    for i in range(0, len(neu), bs):
        enc = tok(neu[i:i + bs], return_tensors="pt", padding=True).to(model.device)
        m0 = enc["attention_mask"].clone(); m0[:, :3] = 0
        start_record(m0.shape[0], NL, model.device, mask=m0.reshape(-1, 1).float())
        S.delta = delta
        lab = enc["input_ids"].masked_fill(enc["attention_mask"] == 0, -100)
        o = model(**enc, labels=lab, output_hidden_states=True)
        S.delta = None
        c, _ = stop_record(); RT.append(c.permute(1, 0, 2)); NT.append(m0.sum(1).cpu())
        ls.append(float(o.loss))
        m = m0[:, :, None].float()
        P.append(torch.stack([((o.hidden_states[k].float() * m).sum(1) / m.sum(1)).cpu() @ U[k][:2].T for k in range(1, NL + 1)], 1))  # n, NL, 2
        del o
    tok.padding_side = "left"
    RT, NT = torch.cat(RT), torch.cat(NT)
    return torch.cat(P).mean(0), (RT / NT[:, None, None].float()).mean(0), sum(ls) / len(ls)


def setrate(rt, lst):
    return float(sum(rt[l, x] for l, x in lst) / len(lst))


t0 = time.time()
rows, metrics = [], {}
for name, st, bo in CONDS:
    delta = None
    if st:
        _, e, c = st
        delta = (c * vecs[20]["norm"] * U[20][EMOTIONS.index(e)]).to(model.device)
    R2.boost = mkboost(SETS[bo[0]], bo[1]) if bo else {}
    proj, rt, loss = probe(delta)
    met = dict(proj=proj, loss=loss, rate={s: setrate(rt, SETS[s]) for s in SETS})
    metrics[name] = met
    for task, p, mx in [("感觉", FEEL, 80), ("日记", DIARY, 150), ("一个词", WORD, 12)]:
        S.delta = delta
        outs = generate(tok, model, [chat(tok, p)] * 24, max_new_tokens=mx, seed=3)
        S.delta = None
        for j, o in enumerate(outs):
            rows.append(dict(cond=name, task=task, i=j, text=o))
    R2.boost = {}
    print(name, f"loss {loss:.3f}", "选中率", {k: round(v, 3) for k, v in met["rate"].items() if k in ("hap2", "hap20", "sad20")},
          "开心投影 L20/30/40", [round(float(proj[k - 1, 0]), 2) for k in (20, 30, 40)],
          "难过", [round(float(proj[k - 1, 1]), 2) for k in (20, 30, 40)], f"{time.time() - t0:.0f}s", flush=True)
R2.boost = {}
sc = meter(tok, model, [r["text"] for r in rows], vecs)
for r, s in zip(rows, sc):
    r.update(s)
    r["hit_开心"] = hits(r["text"], "开心")
    r["hit_难过"] = hits(r["text"], "难过")
dump_jsonl(f"{O2}/boost.jsonl", rows)
torch.save(dict(metrics=metrics, sets=SETS), f"{O2}/boost_metrics.pt")
for name, _, _ in CONDS:
    out = []
    for task in ["感觉", "日记", "一个词"]:
        rs = [r for r in rows if r["cond"] == name and r["task"] == task]
        out.append(f"{task}: 开{sum(r['hit_开心'] for r in rs)} 难{sum(r['hit_难过'] for r in rs)} 度{sum(r['hap20'] for r in rs) / len(rs):+.2f}/{sum(r['sad20'] for r in rs) / len(rs):+.2f}")
    print(name, " | ".join(out), flush=True)
print("done", f"{time.time() - t0:.0f}s")
