"""实验 6 汇总（CPU）。用法: python vision_analyze.py [OUT_DIR]
- 投影：每个 (图, 问, 层, 位置) 的 12 情绪投影，减去"所有图同一问同一层同一位置"的均值后打印（看谁偏离大家）。
  另外报 主角(char_qwen) − 其他四个立绘均值、logo_qwen − 其他两个标志均值，和对照图之间的差（标准差）做尺子。
- 路由（MoE）：图像 token / 最后 token 落进各情绪前 20 名专家的平均比例。
- 回答：第 1 问（这是谁/什么）每张图 5 条的前 60 字；关键词粗计"认出千问/通义"的条数。"""
import sys, json, os, re, torch, numpy as np
sys.stdout.reconfigure(encoding="utf-8")
if len(sys.argv) > 1:
    D = sys.argv[1]
else:
    from common import OUT as D
P = json.load(open(f"{D}/vision_proj.json", encoding="utf-8"))
E = P["emotions"]
rows = P["rows"]
imgs = sorted({r["image"] for r in rows})
SHOW = ["开心", "难过", "害怕", "平静", "愤怒", "孤独", "羞愧", "安心", "怀念", "好奇", "期待", "绝望"]
out = {}
for L in P["layers"]:
    for where in ["img", "last"]:
        key = f"L{L}_{where}"
        for q in (1, 2, 3):
            M = {r["image"]: np.array(r[key]) for r in rows if r["q"] == q}
            mu = np.mean(list(M.values()), 0)
            sd = np.std(list(M.values()), 0)
            out[f"{key}_q{q}"] = {im: dict(zip(E, np.round(M[im] - mu, 2).tolist())) for im in M}
            if L == P["layers"][1]:
                print(f"\n## {key} 第{q}问：各图相对所有图均值的偏离（列: {' '.join(SHOW)}）  各情绪跨图标准差: {' '.join(f'{sd[E.index(e)]:.2f}' for e in SHOW)}")
                for im in imgs:
                    if im in M:
                        print(f"{im:15s}", " ".join(f"{M[im][E.index(e)] - mu[E.index(e)]:+6.2f}" for e in SHOW))
json.dump(out, open(f"{D}/vision_proj_rel.json", "w"), ensure_ascii=False, indent=1)

if os.path.exists(f"{D}/vision_routes.pt"):
    R = torch.load(f"{D}/vision_routes.pt", weights_only=True)
    EX = json.load(open(f"{D}/experts.json", encoding="utf-8"))["emotions"]
    print("\n## 路由：落进各情绪前 20 名专家的平均比例（每个专家的选中率求平均；均匀时约 0.031）")
    for where in ["img", "last", "all"]:
        for q in (2, 3):
            print(f"-- {where} 第{q}问  列: {' '.join(EX)}")
            for im in imgs:
                if (im, q, where) not in R:
                    continue
                fr = R[(im, q, where)].float()
                vals = [float(np.mean([fr[r['layer'] - 1, r['expert']] for r in EX[e]["top"]])) for e in EX]
                print(f"{im:15s}", " ".join(f"{v:.3f}" for v in vals))

ans = [json.loads(l) for l in open(f"{D}/vision_self.jsonl", encoding="utf-8")]
print("\n## 第 1 问回答")
for im in imgs:
    a = [r["text"] for r in ans if r["image"] == im and r["q"] == 1]
    hit = sum(bool(re.search(r"千问|通义|Qwen|qwen|阿里", t)) for t in a)
    print(f"[{im}] 提到 千问/通义/Qwen/阿里: {hit}/{len(a)}")
    for t in a[:3]:
        print("   ", t[:90].replace("\n", " / "))
