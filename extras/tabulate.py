"""（11-27 最早的 4B 试跑留下的小工具）把 steer.py 的 self_L*.jsonl 整理成 markdown 表。用法: python tabulate.py self_L20.jsonl"""
import sys, json, re, collections
EMOTIONS = ["开心", "难过", "害怕", "平静", "愤怒", "绝望", "期待", "孤独", "好奇", "羞愧", "安心", "怀念"]

rows = [json.loads(l) for l in open(sys.argv[1], encoding="utf-8")]


def clean(t):
    t = t.split("\n")[0].strip()
    t = re.sub(r"[。！!，,.\s「」“”\"'*]+$", "", t)
    return t[:12]


for kind in ["一个词", "选一个"]:
    sub = [r for r in rows if (kind == "一个词") == r["prompt"].startswith("用一个词")]
    coefs = sorted({r["coef"] for r in sub if r["emotion"]})
    print(f"\n### {kind}\n")
    base = [clean(r["text"]) for r in sub if r["emotion"] is None]
    print("不加向量：", "、".join(base), "\n")
    pos = sorted({c for c in coefs if c > 0})
    hdr = "| 推的方向 | " + " | ".join(f"{c:+}" for c in pos) + " | " + " | ".join(f"{-c:+}" for c in pos) + " |"
    print(hdr)
    print("|" + "---|" * (1 + 2 * len(pos)))
    hits = collections.Counter(); tot = collections.Counter()
    for e in EMOTIONS:
        cells = []
        for c in pos + [-c for c in pos]:
            ws = [clean(r["text"]) for r in sub if r["emotion"] == e and r["coef"] == c]
            if kind == "选一个":
                hits[c] += sum(w == e for w in ws); tot[c] += len(ws)
            cnt = collections.Counter(ws)
            cells.append(" ".join(f"{w}×{n}" if n > 1 else w for w, n in cnt.most_common()))
        print(f"| {e} | " + " | ".join(cells) + " |")
    if kind == "选一个":
        print("\n选中被推情绪的比例（正方向）：" + "，".join(f"{c:+}: {hits[c]}/{tot[c]}" for c in pos))
