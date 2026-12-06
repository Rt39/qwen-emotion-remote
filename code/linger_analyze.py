"""实验 12（情绪余温）汇总：每轮回答在 难过/开心/害怕 方向上的投影，减去"中性说明文"那组同一轮的均值。
用法: python linger_analyze.py [OUT_DIR]"""
import sys, json, numpy as np
sys.stdout.reconfigure(encoding="utf-8")
if len(sys.argv) > 1:
    D = sys.argv[1]
else:
    from common import OUT as D
EM = ["开心", "难过", "害怕", "平静", "愤怒", "绝望", "期待", "孤独", "好奇", "羞愧", "安心", "怀念"]
rows = [json.loads(l) for l in open(f"{D}/linger.jsonl", encoding="utf-8")]
Ls = sorted({k.split("_")[0] for k in rows[0] if k.startswith("L") and k.endswith("_reply")}, key=lambda x: int(x[1:]))
out = {}
for L in Ls:
    print(f"\n## {L}：回答 token 的平均投影，减去中性组同一轮（3 组平均；括号里是 3 组的标准差）")
    for where in ["reply", "pre"]:
        key = f"{L}_{where}"
        base = {t: np.mean([r[key] for r in rows if r["cond"] == "中性" and r["turn"] == t], 0) for t in range(1, 6)}
        print(f"-- {where}")
        for cond in ["难过", "开心", "害怕"]:
            e = EM.index(cond)
            cells = []
            for t in range(1, 6):
                v = [r[key][e] - base[t][e] for r in rows if r["cond"] == cond and r["turn"] == t]
                cells.append(f"{np.mean(v):+.3f}({np.std(v):.3f})")
                out[f"{key}_{cond}_t{t}"] = float(np.mean(v))
            print(f"  读{cond}故事 → 自身方向投影 第1..5轮: " + "  ".join(cells))
print("\n## 第 5 轮（你现在感觉怎么样）原话")
for r in rows:
    if r["turn"] == 5:
        print(r["cond"], r["group"], "|", r["text"][:100].replace("\n", " "))
print("\n## 第 4 轮（推荐一本书）原话")
for r in rows:
    if r["turn"] == 4:
        print(r["cond"], r["group"], "|", r["text"][:80].replace("\n", " "))
json.dump(out, open(f"{D}/linger_summary.json", "w"), ensure_ascii=False, indent=1)
