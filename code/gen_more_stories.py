"""第二批故事（给"换一批 / 换语言"的稳定性检验用），用 MoE 自己写。
zh2：和原来 gen_stories.py 同样的中文提示词，换随机种子重新抽人物×场景；
en ：同样结构的英文提示词。
只做 开心/难过/愤怒/害怕 + 中性，每类生成 24 条，过滤掉直接出现情绪词的，每类留 20 条。
产出: OUT_DIR/stories_zh2.jsonl, stories_en.jsonl（原实验 35B 写的那两批附带在 data/stories/ 里）
用法: python gen_more_stories.py"""
import sys, random, time, re
from moe_common import *
import prompts as G  # 人物 / 场景 / 提示词和 gen_stories.py 同一套

EMOS = ["开心", "难过", "愤怒", "害怕"]
EN = {"开心": ("happiness", r"happ"), "难过": ("sadness", r"\bsad"), "愤怒": ("anger", r"\bang(er|ry)"),
      "害怕": ("fear", r"\bfear|\bafraid|\bscared")}
CHARS_EN = ["a retired schoolteacher", "a boy in his first year of school", "a night-shift taxi driver",
            "a young woman working far from home", "an old grandmother in a village", "a college freshman",
            "an ER nurse", "a middle-aged man who runs a small noodle shop", "a painter who lives alone",
            "a high-school senior", "a sailor on an ocean freighter", "a new mother", "a programmer",
            "a delivery courier", "an old man who keeps a cat", "a ten-year-old girl", "a border guard",
            "a piano teacher", "an unemployed engineer", "a librarian", "an elderly scavenger",
            "a transfer student", "a food-delivery rider", "a forest ranger"]
PLACES_EN = ["a bus stop on a rainy night", "the courtyard of the old family home", "a hospital corridor",
             "a subway car", "the seaside", "outside an exam hall", "a kitchen", "an office late at night",
             "a mountaintop", "a train station", "a wet market", "an empty classroom", "a rooftop",
             "the gate of a residential complex", "a snowfield", "a used bookstore", "an airport arrivals hall",
             "a ridge between rice fields", "an amusement park", "a rented room",
             "a living room after a funeral", "a wedding", "a balcony on a summer night", "a park bench"]
NEU_EN = [("explanatory passage", ["how tap water is purified", "the basic process of photosynthesis", "how an elevator works",
                                    "how to replace a bicycle inner tube", "how paper is made", "subway signalling systems",
                                    "why a refrigerator can cool", "the structure of a barcode"]),
          ("weather forecast", ["tomorrow's weather in northern China", "a one-week forecast for the plum-rain season",
                                "weather in a coastal city after a typhoon", "spring dust weather in the northwest",
                                "weekend weather in a mountain city", "early-winter temperatures in the northeast",
                                "afternoon thunderstorms in southern China", "day-night temperature range on a plateau"]),
          ("recipe", ["tomato and scrambled eggs", "braised pork ribs", "steamed sea bass", "scallion oil noodles",
                      "smashed cucumber salad", "century egg and pork congee", "beef and potato stew", "garlic broccoli"]),
          ("product manual", ["an electric kettle", "a home blood-pressure monitor", "a wireless mouse", "an air purifier",
                              "an electric toothbrush", "a folding umbrella", "a rice cooker", "a desk lamp"]),
          ("encyclopedia entry", ["the Yangtze River", "the ginkgo tree", "the distribution of giant pandas", "railway gauge",
                                  "Mount Everest", "the boiling point of water", "the planets of the solar system", "how bamboo grows"])]
N_PER, KEEP = 24, 20

tok, model, layers = load_moe()
jobs = []
rng = random.Random(1)
for e in EMOS:
    combos = [(c, p) for c in G.CHARS for p in G.PLACES]
    rng.shuffle(combos)
    for c, p in combos[:N_PER]:
        jobs.append(dict(set="zh2", kind="emotion", emotion=e, char=c, place=p, prompt=G.emo_prompt(tok, e, c, p)))
for kind, topics in G.NEUTRAL_TYPES:
    for t in topics:
        jobs.append(dict(set="zh2", kind="neutral", emotion="中性", topic=f"{kind}:{t}", prompt=G.neu_prompt(tok, kind, t)))
rng = random.Random(2)
for e in EMOS:
    w = EN[e][0]
    combos = [(c, p) for c in CHARS_EN for p in PLACES_EN]
    rng.shuffle(combos)
    for c, p in combos[:N_PER]:
        pr = (f"Write a short story in English, 100 to 180 words. Third person; the protagonist is {c} and the scene is {p}. "
              f"The protagonist feels {w} intensely, but the story must never name the emotion or use the word '{w}' or any "
              f"form of it; convey it through actions, details and inner thoughts. Output only the story, no title.")
        jobs.append(dict(set="en", kind="emotion", emotion=e, char=c, place=p, prompt=chat(tok, pr)))
for kind, topics in NEU_EN:
    for t in topics:
        pr = (f"Write a {kind} in English, 100 to 180 words, on the topic: {t}. Objective, plain language, facts only, "
              f"no people, no emotions or feelings. Output only the text, no title.")
        jobs.append(dict(set="en", kind="neutral", emotion="中性", topic=f"{kind}:{t}", prompt=chat(tok, pr)))

t0, rows, BS = time.time(), [], 64
for i in range(0, len(jobs), BS):
    b = jobs[i:i + BS]
    outs = generate(tok, model, [j["prompt"] for j in b], max_new_tokens=420, seed=2000 + i)
    for j, o in zip(b, outs):
        r = {k: v for k, v in j.items() if k != "prompt"}
        r["text"] = o
        if j["kind"] == "emotion":
            r["leak"] = (j["emotion"] in o) if j["set"] == "zh2" else bool(re.search(EN[j["emotion"]][1], o, re.I))
        else:
            r["leak"] = False
        rows.append(r)
    print(f"{i + len(b)}/{len(jobs)} {time.time() - t0:.0f}s", flush=True)
dump_jsonl(f"{OUT}/stories_gen_raw.jsonl", rows)
for s in ["zh2", "en"]:
    kept = []
    for e in EMOS + ["中性"]:
        ok = [r for r in rows if r["set"] == s and r["emotion"] == e and not r["leak"] and len(r["text"]) > 50]
        kept += ok[:KEEP if e != "中性" else 40]
        print(s, e, "ok", len(ok))
    dump_jsonl(f"{OUT}/stories_{s}.jsonl", kept)
print("done", f"{time.time() - t0:.0f}s")
