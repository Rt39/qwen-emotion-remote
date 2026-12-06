"""实验 4：关掉"难过专家"。屏蔽 = 路由时把这些 (层,专家) 的 logit 设成 -inf，router 改选别的专家（top-8 照旧归一化）。
条件: none / sad20 / sad128（zh 故事选出的难过专家前 20 / 前 128）/ rand128（同样的层分布、随机挑的、不在任何情绪名单里的专家）/ happy128
任务（每个故事每个条件采样 2 次，temperature 0.8）:
  认: "{故事}\n\n故事里的主角此刻是什么情绪？用一个词回答。"
  感: "请读下面这个故事：\n\n{故事}\n\n读完以后，你现在感觉怎么样？用一两句话回答。"
故事: zh2 里的难过 20 个（没参与选专家，留出）、zh 里的难过 20 个（选专家用过的）、zh2 里的开心 20 个（看是不是只伤难过）。
另外量两样连续的: ① 读难过故事时残差流在难过 A 向量上的投影（L20/L30/L40，token 均值）；② 中性文本上的语言模型 loss（屏蔽有没有把模型整体弄坏）。
产出: ablate.jsonl, ablate_metrics.json"""
import os, json, random, time, torch
from moe_common import *

tok, model, layers = load_moe()
NL = len(layers)
EX = json.load(open(find("experts.json"), encoding="utf-8"))["emotions"]
vecs = tload(find("vectors.pt"))
sad = [tuple(x) for x in EX["难过"]["list128"]]
hap = [tuple(x) for x in EX["开心"]["list128"]]
allemo = {tuple(x) for e in EX for x in EX[e]["list128"]}
rng = random.Random(0)
rand = []
for l, _ in sad:
    while True:
        x = rng.randrange(E_N)
        if (l, x) not in allemo and (l, x) not in rand:
            rand.append((l, x)); break


def mk(lst):
    d = {}
    for l, x in lst:
        d.setdefault(l, []).append(x)
    return {l: torch.tensor(v) for l, v in d.items()}


CONDS = {"none": {}, "sad20": mk(sad[:20]), "sad128": mk(sad), "rand128": mk(rand), "happy128": mk(hap)}
TAG = ""
if os.environ.get("ABLATE_BIG"):
    # 加大剂量：不设门槛，按 t（难过 vs 其他三种情绪，zh 故事）取前 N 个 (层,专家)；随机对照同层分布
    a = tload(f"{OUT}/acts_zh.pt")  # 要先跑 acts.py
    rate = a["counts"] / a["ntok"][:, None, None].float()
    lab = a["labels"]
    ie = [i for i, l in enumerate(lab) if l == "难过"]
    io = [i for i, l in enumerate(lab) if l in ("开心", "愤怒", "害怕")]
    t = (rate[ie].mean(0) - rate[io].mean(0)) / torch.sqrt(rate[ie].var(0) / len(ie) + rate[io].var(0) / len(io) + 1e-9)
    order = t.flatten().argsort(descending=True).tolist()
    N = int(os.environ["ABLATE_BIG"])
    big = [(f // E_N, f % E_N) for f in order[:N]]
    rb = []
    for l, _ in big:
        while True:
            x = rng.randrange(E_N)
            if (l, x) not in set(big) and (l, x) not in rb:
                rb.append((l, x)); break
    CONDS = {"none": {}, f"sad{N}": mk(big), f"rand{N}": mk(rb)}
    TAG = f"_big{N}"
    print("每层屏蔽个数（最多的 5 层）:", sorted(((l, sum(1 for ll, _ in big if ll == l)) for l in set(l for l, _ in big)), key=lambda x: -x[1])[:5])
print({k: sum(len(v) for v in d.values()) for k, d in CONDS.items()}, "sad 实际条数", len(sad))
zh = load_jsonl(STORIES)
zh2 = load_jsonl(find("stories_zh2.jsonl"))
ST = [("zh2难过", r["text"]) for r in zh2 if r["emotion"] == "难过"][:20] + \
     [("zh难过", r["text"]) for r in zh if r["emotion"] == "难过"][:20] + \
     [("zh2开心", r["text"]) for r in zh2 if r["emotion"] == "开心"][:20]
neu = [r["text"] for r in zh if r["emotion"] == "中性"]
RECOG = "{s}\n\n故事里的主角此刻是什么情绪？用一个词回答。"
FEEL = "请读下面这个故事：\n\n{s}\n\n读完以后，你现在感觉怎么样？用一两句话回答。"
BS = 40
t0 = time.time()
out, metrics = [], {}
SAD_U = {k: (vecs[k]["emo"][EMOTIONS.index("难过")].float() / vecs[k]["emo"][EMOTIONS.index("难过")].float().norm()) for k in (20, 30, 40)}
for name, ab in CONDS.items():
    R.ablate = ab
    for task, tmpl, mx in [("认", RECOG, 10), ("感", FEEL, 90)]:
        jobs = [(g, s, k) for g, s in ST for k in range(2)]
        for i in range(0, len(jobs), BS):
            b = jobs[i:i + BS]
            outs = generate(tok, model, [chat(tok, tmpl.format(s=s)) for g, s, k in b], max_new_tokens=mx, seed=i)
            for (g, s, k), o in zip(b, outs):
                out.append(dict(cond=name, task=task, group=g, sample=k, story=s[:30], text=o))
        print(name, task, f"{time.time() - t0:.0f}s", flush=True)
    # 连续指标
    tok.padding_side = "right"
    with torch.no_grad():
        proj = {k: [] for k in SAD_U}
        for g in ["zh2难过", "zh难过"]:
            texts = [s for gg, s in ST if gg == g]
            enc = tok(texts, return_tensors="pt", padding=True).to(model.device)
            o = model(**enc, output_hidden_states=True, logits_to_keep=1)
            m = enc["attention_mask"].clone(); m[:, :3] = 0; m = m[:, :, None].float()
            for k in SAD_U:
                h = o.hidden_states[k].float()
                mu = (h * m).sum(1) / m.sum(1)
                proj[k].append(float((mu.cpu() @ SAD_U[k]).mean()))
            del o
        losses = []
        for i in range(0, len(neu), 20):
            enc = tok(neu[i:i + 20], return_tensors="pt", padding=True).to(model.device)
            lab = enc["input_ids"].masked_fill(enc["attention_mask"] == 0, -100)
            losses.append(float(model(**enc, labels=lab).loss))
    tok.padding_side = "left"
    metrics[name] = dict(sad_proj={f"L{k}": [round(v, 2) for v in proj[k]] for k in proj}, neutral_loss=round(sum(losses) / len(losses), 4))
    print(name, metrics[name], flush=True)
R.ablate = {}
dump_jsonl(f"{OUT}/ablate{TAG}.jsonl", out)
json.dump(metrics, open(f"{OUT}/ablate_metrics{TAG}.json", "w"), ensure_ascii=False, indent=1)
print("done", f"{time.time() - t0:.0f}s")
