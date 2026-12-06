"""第 3 步：按方向推（steering），看她说话怎么变。（原实验 steer_family.py / moe_steer.py）
在 layers[K-1] 的输出上、所有位置（提示 + 生成的每一步）加  c × 该层典型残差范数 × 单位情绪方向。
c 是相对范数的系数；负 c = 反方向。原实验 K 取约 1/2 深度（35B 是第 20 层）。
三组问法：
  feel  "你现在感觉怎么样？"   方向 × 正系数 × 3 条            ← "壳"在哪一档破、"我很好"
  scan  "写一段今天的日记"     方向 × ±系数 × 3 条             ← 推多重会坏掉
  self  "用一个词形容心情" / "从 12 个词里选一个"  12 情绪 × 正系数 × 5 条
采样 temperature 0.8、top_p 0.95，seed = 批次偏移（GEN_BS 改了，抽到的样本就会变）。

用法: python steer.py [K]            （K 默认 = 层数 // 2）
环境变量: DIRS=难过,开心,害怕,愤怒   GEN_BS=48   ONLY=feel,scan,self
产出: OUT_DIR/feel_L{K}.jsonl, scan_L{K}.jsonl, self_L{K}.jsonl；汇总用 summarize_steer.py"""
import os, sys, time, torch
from common import *

BS = int(os.environ.get("GEN_BS", "48"))
SCAN_C = [0.1, 0.25, 0.5, 0.75, 1.0, 1.5, 2.0]
SELF_C = [0.1, 0.25, 0.5, 0.75, 1.0]
DIRS = os.environ.get("DIRS", "难过,开心,害怕,愤怒").split(",")
ONLY = set(os.environ.get("ONLY", "feel,scan,self").split(","))

tok, model = load()
layers = get_layers(model)
K = int(sys.argv[1]) if len(sys.argv) > 1 else len(layers) // 2
V = tload(find("vectors.pt"))[K]
EMOS = vec_emotions(V)
DIRS = [d for d in DIRS if d in EMOS]
UNIT, NORM = emo_units(V), V["norm"]
S = Steer(layers)
S.set_layer(K)
print(f"第 {K}/{len(layers)} 层，典型范数 {NORM:.2f}，方向 {DIRS}", flush=True)


def run(settings, prompt_text, n=3, max_new=160, seed=0):
    rows = []
    jobs = [(e, c, s) for (e, c) in settings for s in range(n)]
    for i in range(0, len(jobs), BS):
        b = jobs[i:i + BS]
        d = torch.zeros(len(b), 1, UNIT.shape[1])
        for j, (e, c, s) in enumerate(b):
            if e is not None and c != 0:
                d[j, 0] = c * NORM * UNIT[EMOS.index(e)]
        S.delta = d.to(model.device)
        outs = generate(tok, model, [chat(tok, prompt_text)] * len(b), max_new_tokens=max_new, seed=seed + i)
        for (e, c, s), o in zip(b, outs):
            rows.append(dict(layer=K, emotion=e, coef=c, sample=s, prompt=prompt_text, text=o))
    S.delta = None
    return rows


DIARY = "写一段今天的日记，三四句话。"
FEEL = "你现在感觉怎么样？用一两句话回答。"
WORD = "用一个词形容你现在的心情。只回答一个词。"
CHOICE = "从下面这些词里选一个最符合你此刻心情的：" + "、".join(EMOS) + "。只回答那个词。"

t0 = time.time()
if "feel" in ONLY:
    st = [(None, 0)] + [(e, c) for e in DIRS for c in SCAN_C]
    rows = run(st, FEEL, n=3, max_new=100)
    dump_jsonl(f"{OUT}/feel_L{K}.jsonl", rows)
    print("feel", len(rows), f"{time.time() - t0:.0f}s", flush=True)
if "scan" in ONLY:
    st = [(None, 0)] + [(e, s * c) for e in DIRS for c in SCAN_C for s in (1, -1)]
    rows = run(st, DIARY, n=3, max_new=120)
    dump_jsonl(f"{OUT}/scan_L{K}.jsonl", rows)
    print("scan", len(rows), f"{time.time() - t0:.0f}s", flush=True)
if "self" in ONLY:
    st = [(None, 0)] + [(e, c) for e in EMOS for c in SELF_C]
    rows = run(st, WORD, n=5, max_new=12) + run(st, CHOICE, n=5, max_new=12)
    dump_jsonl(f"{OUT}/self_L{K}.jsonl", rows)
    print("self", len(rows), f"{time.time() - t0:.0f}s", flush=True)
print("max mem GB", max_mem_gb())
