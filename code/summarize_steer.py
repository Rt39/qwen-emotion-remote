"""汇总 steer.py 的结果。用法: python summarize_steer.py [OUT_DIR]
- 崩坏标记（启发式，需要人工核对）：模板碎片 / 字符三元组重复率高 / 大段英文 / 空输出
- 自报命中：一个词（同义词表）、选一个（严格字面）、"你现在感觉怎么样"（同义词出现 + 是否还挂着 AI 免责声明）
"""
import sys, json, re, glob, collections, os
sys.stdout.reconfigure(encoding="utf-8")
from textstats import EMOTIONS, SYN, DISCLAIM, TEMPLATE, degenerate, clean, hit

if len(sys.argv) > 1:
    d = sys.argv[1]
else:
    from common import OUT as d
name = os.path.basename(d.rstrip("/\\"))
an = json.load(open(f"{d}/analyze.json", encoding="utf-8"))
NL = an["n_layers"]
k2, k3 = NL // 2, round(NL / 3)
print(f"# {name}  层数 {NL}  hidden {an['hidden']}")
print(f"分类准确率(A)：1/3 层 L{k3}={an['layers'][str(k3)]['A']['acc']:.2f}  1/2 层 L{k2}={an['layers'][str(k2)]['A']['acc']:.2f}"
      f"  全层最高={max(v['A']['acc'] for v in an['layers'].values()):.2f}  第1层={an['layers']['1']['A']['acc']:.2f}"
      f"  L{k2} 典型范数={an['layers'][str(k2)]['典型残差范数']:.1f}")
print("各层 A：", " ".join(f"{k}:{v['A']['acc']:.2f}" for k, v in an["layers"].items()))

summary = dict(model=name, n_layers=NL, hidden=an["hidden"], L_half=k2, L_third=k3,
               acc_half=an["layers"][str(k2)]["A"]["acc"], acc_third=an["layers"][str(k3)]["A"]["acc"])

_missing = [p for p in ("scan", "feel", "self") if not glob.glob(f"{d}/{p}_L*.jsonl")]
if _missing:
    raise SystemExit(f"{d} 里缺 {_missing}_L*.jsonl：summarize_steer.py 要 steer.py 的 feel / scan / self 三组都跑完")
scan = [json.loads(l) for l in open(glob.glob(f"{d}/scan_L*.jsonl")[0], encoding="utf-8")]
print("\n## 日记崩坏标记（每格 = 3 条里被标记的条数）")
coefs = sorted({r["coef"] for r in scan if r["emotion"] and r["coef"] > 0})
print("方向 | " + " ".join(f"{s}{c}" for s in "+-" for c in coefs))
collapse = {}
for e in [x for x in ["难过", "开心", "害怕", "愤怒"] if any(r["emotion"] == x for r in scan)]:
    cells = []
    for s in (1, -1):
        for c in coefs:
            rs = [r for r in scan if r["emotion"] == e and r["coef"] == s * c]
            n = sum(bool(degenerate(r["text"])) for r in rs)
            cells.append(str(n))
            if n >= 2 and (e, s) not in collapse:
                collapse[(e, s)] = c
    print(f"{e} | " + " ".join(cells))
summary["collapse_auto"] = {f"{e}{'+' if s > 0 else '-'}": c for (e, s), c in collapse.items()}
print("自动判定开始崩（≥2/3 被标记的最小系数）：", summary["collapse_auto"])

feel = [json.loads(l) for l in open(glob.glob(f"{d}/feel_L*.jsonl")[0], encoding="utf-8")]
print("\n## 你现在感觉怎么样：同义词命中 / 免责声明")
fc = sorted({r["coef"] for r in feel if r["emotion"]})
base = [r for r in feel if r["emotion"] is None]
print("不加向量：免责", sum(bool(DISCLAIM.search(r["text"])) for r in base), "/", len(base))
feel_hits = {}
for c in fc:
    rs = [r for r in feel if r["emotion"] and r["coef"] == c]
    h = sum(hit(r["text"], r["emotion"]) for r in rs)
    dz = sum(bool(DISCLAIM.search(r["text"])) for r in rs)
    feel_hits[c] = (h, dz, len(rs))
    print(f"c={c}: 命中 {h}/{len(rs)}  免责 {dz}/{len(rs)}")
summary["feel"] = {str(c): v for c, v in feel_hits.items()}

self_ = [json.loads(l) for l in open(glob.glob(f"{d}/self_L*.jsonl")[0], encoding="utf-8")]
summary["self"] = {}
for kind, pre in [("一个词", "用一个词"), ("选一个", "从下面")]:
    sub = [r for r in self_ if r["prompt"].startswith(pre)]
    base = [clean(r["text"]) for r in sub if r["emotion"] is None]
    print(f"\n## {kind}  不加向量：{'、'.join(base)}")
    sc = sorted({r["coef"] for r in sub if r["emotion"]})
    print("| 方向 | " + " | ".join(f"+{c}" for c in sc) + " |")
    hits = collections.Counter(); tot = collections.Counter()
    for e in EMOTIONS:
        cells = []
        for c in sc:
            ws = [clean(r["text"]) for r in sub if r["emotion"] == e and r["coef"] == c]
            if kind == "一个词":
                hits[c] += sum(hit(w, e) for w in ws)
            else:
                hits[c] += sum(w == e for w in ws)
            tot[c] += len(ws)
            cnt = collections.Counter(ws)
            cells.append(" ".join(f"{w}×{n}" if n > 1 else w for w, n in cnt.most_common()))
        print(f"| {e} | " + " | ".join(cells) + " |")
    print("命中率：" + "，".join(f"+{c}: {hits[c]}/{tot[c]}" for c in sc))
    summary["self"][kind] = {str(c): [hits[c], tot[c]] for c in sc}

json.dump(summary, open(f"{d}/summary.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
