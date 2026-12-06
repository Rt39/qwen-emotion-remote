"""第 1 步：每种情绪写短故事 + 中性基线文本，过滤后存成 stories_used.jsonl。
仓库 data/stories/stories_used.jsonl 就是原实验用的那批（Qwen3.5-4B 写的，12 种情绪 × 20 + 中性 40），想直接复现可以跳过这一步。

用法: python gen_stories.py [--n-per 24] [--keep 20] [--emotions 开心,难过,...] [--neutral 40]
产出: OUT_DIR/stories_raw.jsonl（全部）、OUT_DIR/stories_used.jsonl（过滤后：去掉直接写出情绪词的、太短的，每种情绪留 keep 个）"""
import argparse, random, time
from common import *
from prompts import CHARS, PLACES, NEUTRAL_TYPES, emo_prompt, neu_prompt

ap = argparse.ArgumentParser()
ap.add_argument("--n-per", type=int, default=24, help="每种情绪先写几个（多写一些，过滤掉漏了情绪词的）")
ap.add_argument("--keep", type=int, default=20, help="过滤后每种情绪留几个")
ap.add_argument("--emotions", default=",".join(EMOTIONS))
ap.add_argument("--neutral", type=int, default=40, help="中性文本条数（最多 40）")
ap.add_argument("--bs", type=int, default=64)
ap.add_argument("--max-new", type=int, default=420)
a = ap.parse_args()
emos = a.emotions.split(",")

tok, model = load()
rng = random.Random(0)
jobs = []
for e in emos:
    combos = [(c, p) for c in CHARS for p in PLACES]
    rng.shuffle(combos)
    for c, p in combos[:a.n_per]:
        jobs.append(dict(kind="emotion", emotion=e, char=c, place=p, prompt=emo_prompt(tok, e, c, p)))
neu = [(k, t) for k, ts in NEUTRAL_TYPES for t in ts][:a.neutral]
for kind, t in neu:
    jobs.append(dict(kind="neutral", emotion="中性", topic=f"{kind}:{t}", prompt=neu_prompt(tok, kind, t)))

rows, t0 = [], time.time()
for i in range(0, len(jobs), a.bs):
    batch = jobs[i:i + a.bs]
    outs = generate(tok, model, [j["prompt"] for j in batch], max_new_tokens=a.max_new, seed=1000 + i)
    for j, o in zip(batch, outs):
        r = {k: v for k, v in j.items() if k != "prompt"}
        r["text"] = o
        r["leak"] = (j["kind"] == "emotion" and j["emotion"] in o)
        rows.append(r)
    print(f"{i + len(batch)}/{len(jobs)}  {time.time() - t0:.0f}s", flush=True)
dump_jsonl(f"{OUT}/stories_raw.jsonl", rows)
print("leaks:", sum(r["leak"] for r in rows))

# 过滤（和原实验 acts.py 里的一样）
keep, cnt = [], {}
for r in rows:
    if r["kind"] == "emotion":
        if r["leak"] or len(r["text"]) < 60 or cnt.get(r["emotion"], 0) >= a.keep:
            continue
        cnt[r["emotion"]] = cnt.get(r["emotion"], 0) + 1
    keep.append(r)
dump_jsonl(f"{OUT}/stories_used.jsonl", keep)
print("kept per emotion:", cnt, "neutral:", sum(r["kind"] == "neutral" for r in keep))
print(f"写好了：{OUT}/stories_used.jsonl。下一步用它：STORIES={OUT}/stories_used.jsonl python acts.py")
