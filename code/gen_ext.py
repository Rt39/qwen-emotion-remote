"""实验 8/9 用的扩展情绪故事（MoE 自己写）。提示词和 gen_stories.py 的情绪故事完全同一个模板
（第三人称、100–200 字、不许出现情绪词本身），人物×场景随机抽。
- WORDS：约 100 个中文情绪词（参照 Anthropic《Emotion concepts and their function》171 词的覆盖面自己挑的中文常用词，
  不是原表逐词翻译），每词 N_PER 个故事；嫉妒/困倦/害羞（实验 8 要推的）每词 20 个。
- 概念"奶茶"：同样人物×场景，故事围绕一杯奶茶，不要求情绪，20 个。
用法: python gen_ext.py [每词故事数=8] [批大小=96]
产出: OUT_DIR/stories_ext.jsonl（原实验 35B 写的那批附带在 data/stories/stories_ext.jsonl）"""
import sys, random, time
from moe_common import *
import prompts as G

WORDS = ("开心 快乐 狂喜 满足 平静 安宁 放松 如释重负 感激 骄傲 自豪 爱 温柔 喜爱 希望 乐观 兴奋 热情 好笑 顽皮 "
         "好奇 着迷 受启发 敬畏 惊讶 惊喜 怀念 感伤 苦乐参半 忧郁 难过 悲痛 心碎 孤独 想家 失望 后悔 内疚 羞愧 尴尬 "
         "害羞 屈辱 嫉妒 羡慕 怨恨 苦涩 愤怒 暴怒 烦躁 恼火 沮丧 义愤 轻蔑 厌恶 憎恨 报复心 害怕 恐惧 焦虑 紧张 "
         "担心 惊慌 不安全感 脆弱 绝望 无望 抑郁 麻木 空虚 无聊 困倦 疲惫 慵懒 舒适 安全感 信任 同情 怜悯 感动 "
         "渴望 思念 困惑 茫然 不知所措 压力 紧绷 坐立不安 不耐烦 急切 坚定 自信 得意 傲慢 叛逆 怀疑 警惕 犹豫 "
         "无助 被背叛 委屈 淘气 满足感 释然 期待 安心").split()
WORDS = list(dict.fromkeys(WORDS))
BIG = {"嫉妒": 20, "困倦": 20, "害羞": 20}
N_PER = int(sys.argv[1]) if len(sys.argv) > 1 else 8

tok, model, layers = load_moe()
rng = random.Random(7)
combos = [(c, p) for c in G.CHARS for p in G.PLACES]
jobs = []
for w in WORDS:
    rng.shuffle(combos)
    for c, p in combos[:BIG.get(w, N_PER)]:
        jobs.append(dict(kind="emotion", emotion=w, char=c, place=p, prompt=G.emo_prompt(tok, w, c, p)))
rng.shuffle(combos)
for c, p in combos[:20]:
    pr = chat(tok, f"写一个100到200字的中文短故事。第三人称，主角是{c}，场景在{p}。故事围绕一杯奶茶展开，"
                   f"要写到奶茶的样子、味道和细节。只输出故事正文，不要标题。")
    jobs.append(dict(kind="concept", emotion="奶茶", char=c, place=p, prompt=pr))
print(len(WORDS), "words", len(jobs), "jobs", flush=True)
t0, rows, BS = time.time(), [], int(sys.argv[2]) if len(sys.argv) > 2 else 96
for i in range(0, len(jobs), BS):
    b = jobs[i:i + BS]
    outs = generate(tok, model, [j["prompt"] for j in b], max_new_tokens=360, seed=5000 + i)
    for j, o in zip(b, outs):
        r = {k: v for k, v in j.items() if k != "prompt"}
        r["text"] = o
        r["leak"] = j["kind"] == "emotion" and j["emotion"] in o
        rows.append(r)
    print(f"{i + len(b)}/{len(jobs)} {time.time() - t0:.0f}s", flush=True)
    dump_jsonl(f"{OUT}/stories_ext_partial.jsonl", rows)
dump_jsonl(f"{OUT}/stories_ext.jsonl", rows)
print("leaks", sum(r["leak"] for r in rows), "done", f"{time.time() - t0:.0f}s")
