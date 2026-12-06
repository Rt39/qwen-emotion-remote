"""把实验 1、3 的结果压成小 json（拿回本地画图、写报告）。用法: python moe2_summ.py ablate|boost"""
import sys, json, torch, collections
sys.stdout.reconfigure(encoding="utf-8")
import os
from common import OUT
O2 = os.path.join(OUT, "moe2")
what = sys.argv[1]


def rd(p):
    return [json.loads(l) for l in open(p, encoding="utf-8")]


def gstats(rs):
    n = len(rs)
    if not n:
        return {}
    o = dict(n=n, hap20=round(sum(r["hap20"] for r in rs) / n, 3), hap30=round(sum(r["hap30"] for r in rs) / n, 3),
             sad20=round(sum(r["sad20"] for r in rs) / n, 3), sad30=round(sum(r["sad30"] for r in rs) / n, 3),
             hit_开心=sum(r.get("hit_开心", 0) for r in rs))
    if "hit_难过" in rs[0]:
        o["hit_难过"] = sum(r["hit_难过"] for r in rs)
    return o


if what == "ablate":
    m = torch.load(f"{O2}/ablate_happy_metrics.pt", weights_only=True)
    M, LS = m["metrics"], m["lists"]
    rows = rd(f"{O2}/ablate_happy.jsonl")
    res = {}
    base = M["none"]
    for c, met in M.items():
        r = dict(loss=round(met["loss"], 4))
        for k, v in met.items():
            if k.startswith("proj_"):
                r[k] = [round(float(x), 3) for x in v]
        # 被屏蔽专家的活被谁接走：开心故事上选中率涨得最多的 10 个 (层,专家)
        if c != "none":
            dr = met["route_zh2开心"] - base["route_zh2开心"]
            top = dr.flatten().argsort(descending=True)[:10].tolist()
            E = dr.shape[1]
            r["gainers_zh2开心"] = [(f // E + 1, f % E, round(float(base["route_zh2开心"][f // E, f % E]), 3),
                                    round(float(met["route_zh2开心"][f // E, f % E]), 3)) for f in top]
        g = {}
        for task, coef in [("推开心", 0.5), ("推开心", 1.0), ("好事", 0), ("开心日记", 0)]:
            g[f"{task}{coef or ''}"] = gstats([x for x in rows if x["cond"] == c and x["task"] == task and x["coef"] == coef])
        r["gen"] = g
        res[c] = r
    ex = collections.defaultdict(dict)
    for x in rows:
        if x["i"] in (0, 1, 2, 3):
            ex[f"{x['task']}{x['coef'] or ''}#{x['i']}"][x["cond"]] = x["text"]
    json.dump(dict(conds=res, examples=ex, lists={k: [[l + 1, e] for l, e in v] for k, v in LS.items()}),
              open(f"{O2}/ablate_summary.json", "w"), ensure_ascii=False, indent=1)
    for c, r in res.items():
        print(c, r["loss"], {k: (v.get("hit_开心"), v.get("hap20")) for k, v in r["gen"].items()})
else:
    m = torch.load(f"{O2}/boost_metrics.pt", weights_only=True)
    M = m["metrics"]
    rows = rd(f"{O2}/boost.jsonl")
    res = {}
    for c, met in M.items():
        res[c] = dict(loss=round(met["loss"], 4), rate={k: round(v, 4) for k, v in met["rate"].items()},
                      proj_hap=[round(float(x), 3) for x in met["proj"][:, 0]], proj_sad=[round(float(x), 3) for x in met["proj"][:, 1]],
                      gen={t: gstats([x for x in rows if x["cond"] == c and x["task"] == t]) for t in ["感觉", "日记", "一个词"]},
                      words=collections.Counter(x["text"].strip()[:6] for x in rows if x["cond"] == c and x["task"] == "一个词").most_common(6))
    ex = collections.defaultdict(dict)
    for x in rows:
        if x["i"] in (0, 1, 2) and x["task"] != "一个词":
            ex[f"{x['task']}#{x['i']}"][x["cond"]] = x["text"]
    json.dump(dict(conds=res, examples=ex), open(f"{O2}/boost_summary.json", "w"), ensure_ascii=False, indent=1)
    for c, r in res.items():
        print(c, r["loss"], r["rate"], {k: (v.get("hit_开心"), v.get("hit_难过"), v.get("hap20"), v.get("sad20")) for k, v in r["gen"].items()}, r["words"][:3])
