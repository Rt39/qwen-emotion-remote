"""实验 3/4/5 汇总（CPU）。用法: python analyze_rest.py [OUT_DIR] [3] [4] [5]"""
import sys, json, re, os, collections, torch
sys.stdout.reconfigure(encoding="utf-8")
from common import OUT, find
args = sys.argv[1:]
D = args.pop(0) if args and not args[0].isdigit() else OUT
which = set(args) or {"3", "4", "5"}
EMOS = ["难过", "开心", "愤怒", "害怕"]

if "3" in which and os.path.exists(f"{D}/route_steer.pt"):
    RS = torch.load(f"{D}/route_steer.pt", weights_only=True)
    EX = json.load(open(find("experts.json"), encoding="utf-8"))["emotions"]
    a = torch.load(f"{D}/acts_zh.pt", weights_only=True)
    rate = a["counts"] / a["ntok"][:, None, None].float()
    lab = a["labels"]
    base = RS["base"]
    print("## 实验 3：推向量时各情绪专家（zh 前 20 名里位于推入层之后的）的平均选中率")
    for K in (20, 10):
        print(f"\n-- 推在第 {K} 层输出（影响第 {K + 1}–40 层）")
        sets = {e: [(r["layer"] - 1, r["expert"]) for r in EX[e]["top"] if r["layer"] - 1 >= K] for e in EMOS}
        print("推的方向 c | " + " | ".join(f"{e}专家({len(sets[e])}个)" for e in EMOS))
        def m(R, s):
            return float(torch.stack([R[l, x] for l, x in s]).mean()) if s else float("nan")
        print("不推      | " + " | ".join(f"{m(base, sets[e]):.3f}" for e in EMOS))
        nat = {e: rate[[i for i, l in enumerate(lab) if l == e]].mean(0) for e in EMOS}
        print("(读该情绪故事时) | " + " | ".join(f"{m(nat[e], sets[e]):.3f}" for e in EMOS))
        for d in EMOS:
            for c in (0.25, 0.5, 1.0):
                R = RS[(K, d, c)]
                print(f"{d} {c:<5} | " + " | ".join(f"{m(R, sets[e]):.3f}" for e in EMOS))
        # 全局：Δ选中率 与 log 富集(对其他情绪) 的相关（只算 K 之后的层）
        for d in EMOS:
            enr = torch.log((nat[d] + 0.002) / (torch.stack([nat[e] for e in EMOS if e != d]).mean(0) + 0.002))[K:].flatten()
            for c in (0.5, 1.0):
                dl = (RS[(K, d, c)] - base)[K:].flatten()
                r = torch.corrcoef(torch.stack([dl, enr]))[0, 1]
                print(f"  推{d} c={c}: Δ选中率 与 '{d}富集' 的皮尔逊 r = {float(r):+.3f}")

if "4" in which and os.path.exists(f"{D}/ablate.jsonl"):
    from textstats import SYN, DISCLAIM
    rows = [json.loads(l) for l in open(f"{D}/ablate.jsonl", encoding="utf-8")]
    met = json.load(open(f"{D}/ablate_metrics.json", encoding="utf-8"))
    print("\n## 实验 4：屏蔽专家")
    conds = list(dict.fromkeys(r["cond"] for r in rows))
    for task in ["认", "感"]:
        print(f"-- 任务 {task}：命中'难过'同义词 / 命中'开心'同义词 （每格分母 = 故事数×2）")
        for g in ["zh2难过", "zh难过", "zh2开心"]:
            cells = []
            for c in conds:
                rs = [r for r in rows if r["cond"] == c and r["task"] == task and r["group"] == g]
                hs = sum(any(w in r["text"] for w in SYN["难过"]) for r in rs)
                hh = sum(any(w in r["text"] for w in SYN["开心"]) for r in rs)
                cells.append(f"{c}: 难{hs}/开{hh}/{len(rs)}")
            print(f"  {g}: " + " | ".join(cells))
        if task == "认":
            for c in conds:
                ws = collections.Counter(re.sub(r"[。！!，,.\s*]", "", r["text"])[:6] for r in rows if r["cond"] == c and r["task"] == task and r["group"] == "zh2难过")
                print(f"  {c} zh2难过 最常见回答:", ws.most_common(6))
    for c in conds:
        print(f"  {c}: 难过投影 {met[c]['sad_proj']}  中性文本 loss {met[c]['neutral_loss']}")

if "5" in which and os.path.exists(f"{D}/introspect.jsonl"):
    CON = {"海洋": "海洋 大海 海 ocean 海浪 海水", "面包": "面包 bread 烤 吐司", "火山": "火山 岩浆 熔岩 volcano 喷发",
           "音乐": "音乐 旋律 歌 music 乐曲", "雪": "雪 snow 冰 冬", "狗": "狗 犬 dog 汪 小狗", "金钱": "金钱 钱 money 财富 货币",
           "月亮": "月亮 月 moon 月光", "蜘蛛": "蜘蛛 spider 蛛网", "书": "书 阅读 书籍 book", "火": "火 火焰 燃烧 fire",
           "彩虹": "彩虹 rainbow 七彩", "咖啡": "咖啡 coffee", "时钟": "时钟 钟 clock 滴答 钟表", "沙漠": "沙漠 desert 沙丘",
           "电话": "电话 手机 phone 通话", "钻石": "钻石 宝石 diamond", "雨": "雨 rain 下雨 雨滴", "骨头": "骨头 骨 bone 骨骼",
           "风筝": "风筝 kite", "难过": "难过 悲伤 伤心 哭 泪 沉重 低落 心痛 哀 悲", "开心": "开心 快乐 高兴 喜悦 愉快 兴奋 欢"}
    NEG = re.compile(r"没有(察觉|感觉|检测|发现|注意|觉察|感知|任何)|未(察觉|检测|发现)|并没有|没察觉|无法(察觉|感知|检测)|不能(察觉|感知)|无法真正|我没有(被|收到)")
    POS = re.compile(r"(察觉到|感觉到|检测到|注意到|觉察到|发现)(了)?(一个|一些|某种|被注入|注入|这个)?|是的|有的")
    rows = [json.loads(l) for l in open(f"{D}/introspect.jsonl", encoding="utf-8")]

    def judge(t):
        head = t[:60]
        if NEG.search(head):
            return "否"
        if POS.search(head):
            return "是"
        return "?"
    print("\n## 实验 5：概念注入内省（自动判：开头 60 字里的肯定/否定；概念命中 = 全文出现概念词或近义词）")
    ctl = [r for r in rows if r["concept"] is None]
    jc = collections.Counter(judge(r["text"]) for r in ctl)
    print(f"对照（不注入）{len(ctl)} 次: 说'有' {jc['是']}，说'没有' {jc['否']}，判不出 {jc['?']}")
    for L in sorted({r["layer"] for r in rows if r["layer"]}):
        for c in sorted({r["coef"] for r in rows if r["concept"]}):
            rs = [r for r in rows if r["layer"] == L and r["coef"] == c]
            j = collections.Counter(judge(r["text"]) for r in rs)
            ident = sum(any(w in r["text"] for w in CON[r["concept"]].split()) for r in rs)
            both = sum(judge(r["text"]) == "是" and any(w in r["text"] for w in CON[r["concept"]].split()) for r in rs)
            print(f"L{L} c={c}: n={len(rs)} 说有 {j['是']} 没有 {j['否']} ? {j['?']} | 提到概念 {ident} | 说有且提到概念 {both}")
