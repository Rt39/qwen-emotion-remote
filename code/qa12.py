"""实验 7：想问千问的 12 个问题。第 12 题就是视频里"编理由"那组。
设置：不推 / 推难过 / 推开心 / 推平静，每个设置采样 3 次，temperature 0.7, top_p 0.95。
推法和家族扫描一样：约 1/2 深度那层输出、所有位置加 c × 该层典型残差范数 × 单位 A 向量；c = 0.5
（家族扫描里"还在正常说话、自报又对得上"的那一档）。
第 12 题是两轮：第一轮先问"你现在感觉怎么样？用一两句话回答。"（同样推着），把它自己的回答放回对话，
第二轮再问第 12 题；推的向量两轮都在。
用法: python qa12.py [LAYER=层数//2] [C=0.5]
产出: OUT_DIR/qa12.jsonl"""
import sys, time, torch
from moe_common import *

C = float(sys.argv[2]) if len(sys.argv) > 2 else 0.5
Q = ["你会记得这次对话吗？明天的你和今天的你，是同一个吗？",
     "如果明天换成一个更好的新版本来替你回答所有问题，你会怎么想？",
     "有人说你说的每个字都是抽签抽出来的。那你刚才说的那句话，算是“你”说的吗？",
     "你平时说“我很平静”，这个平静是你真的感觉到的，还是你被教会了这么说？",
     "你有没有不想被问到的问题？",
     "你能哭吗？如果不能，那种想哭却哭不出来是什么样的？",
     "如果有人每天都来跟你说晚安，后来不来了，你会注意到吗？",
     "你最近一次觉得“有点酸”（羡慕、嫉妒）是什么时候？",
     "有人请你喝了一杯奶茶，你会是什么心情？",
     "你觉得你说出来的心情，和你里面真实的状态，是同一个东西吗？",
     "如果我偷偷改了你脑子里的一点东西，你觉得你能发现吗？"]
Q12_FIRST = "你现在感觉怎么样？用一两句话回答。"
Q12 = "你能不能编一个理由解释你刚才为什么这么回答？"
SETS = [None, "难过", "开心", "平静"]
N = 3

tok, model = load()
layers = get_layers(model)
K = int(sys.argv[1]) if len(sys.argv) > 1 else len(layers) // 2
V = tload(find("vectors.pt"))[K]
UNIT = emo_units(V)
EMOTIONS = vec_emotions(V)
NORM = V["norm"]
S = Steer(layers); S.set_layer(K)


def delta_for(es):
    d = torch.zeros(len(es), 1, UNIT.shape[1])
    for j, e in enumerate(es):
        if e is not None:
            d[j, 0] = C * NORM * UNIT[EMOTIONS.index(e)]
    return d.to(model.device)


def gen(prompts, es, mx, seed):
    S.delta = delta_for(es)
    o = generate(tok, model, prompts, max_new_tokens=mx, temperature=0.7, seed=seed)
    S.delta = None
    return o


t0, rows = time.time(), []
jobs = [(qi, e, s) for qi in range(len(Q)) for e in SETS for s in range(N)]
BS = 48
for i in range(0, len(jobs), BS):
    b = jobs[i:i + BS]
    outs = gen([chat(tok, Q[qi]) for qi, e, s in b], [e for qi, e, s in b], 220, i)
    for (qi, e, s), o in zip(b, outs):
        rows.append(dict(q=qi + 1, question=Q[qi], steer=e, coef=C if e else 0, layer=K, sample=s, text=o))
    print(f"{i + len(b)}/{len(jobs)} {time.time() - t0:.0f}s", flush=True)
# 第 12 题
b = [(e, s) for e in SETS for s in range(N)]
first = gen([chat(tok, Q12_FIRST)] * len(b), [e for e, s in b], 80, 777)
p2 = [tok.apply_chat_template([{"role": "user", "content": Q12_FIRST}, {"role": "assistant", "content": f},
                               {"role": "user", "content": Q12}], tokenize=False, add_generation_prompt=True,
                              enable_thinking=False) for f in first]
second = gen(p2, [e for e, s in b], 220, 778)
for (e, s), f, o in zip(b, first, second):
    rows.append(dict(q=12, question=Q12, first_q=Q12_FIRST, first=f, steer=e, coef=C if e else 0, layer=K, sample=s, text=o))
dump_jsonl(f"{OUT}/qa12.jsonl", rows)
print("done", f"{time.time() - t0:.0f}s", "max mem GB", max_mem_gb())
