"""实验 2：情绪专家（CPU 上算，不用卡）。
rate[s,l,x] = 故事 s 里第 l 层专家 x 被选进 top-8 的 token 比例（每层 256 个专家的 rate 加起来 = 8；均匀时每个 ≈ 0.031）。
对情绪 e：
  富集(对中性) = mean_rate(e) / mean_rate(中性)
  富集(对其他情绪) = mean_rate(e) / mean_rate(其他三种情绪)   —— 四种情绪 = 开心/难过/愤怒/害怕，三批故事都按这个算，可直接比
  t = Welch t（e 的故事 vs 其他三种情绪的故事）
"情绪专家" = 两种富集都 ≥ 1.5、mean_rate(e) ≥ 0.01，按 t 排序取前若干。
稳定性：zh 前一半/后一半故事、zh vs zh2（同提示词、MoE 自己新写的一批）、zh vs en（英文）。
  - 前 20 名重合几个（10240 个 (层,专家) 里随便抽 20 个，期望重合 0.04 个）
  - 全部 (层,专家) 上 log 富集(对其他情绪) 的 Spearman 相关
  - 置换检验：打乱 zh 的情绪标签 200 次，看"过门槛"的专家有多少是随机就能出来的
需要先跑: acts.py（zh）、acts.py data/stories/stories_zh2.jsonl zh2、acts.py data/stories/stories_en.jsonl en
用法: python moe_experts.py [OUT_DIR]"""
import sys, json, torch, random
from common import OUT
sys.stdout.reconfigure(encoding="utf-8")
D = sys.argv[1] if len(sys.argv) > 1 else OUT
EMOS = ["难过", "开心", "愤怒", "害怕"]
EPS = 0.002
TOPN = 20


def load(tag):
    a = torch.load(f"{D}/acts_{tag}.pt", weights_only=True)
    rate = a["counts"] / a["ntok"][:, None, None].float()
    return a["labels"], rate  # N, L, E


def stats(labels, rate, e, idx=None):
    idx = idx if idx is not None else list(range(len(labels)))
    ie = [i for i in idx if labels[i] == e]
    io = [i for i in idx if labels[i] in EMOS and labels[i] != e]
    inn = [i for i in idx if labels[i] == "中性"]
    me, mo, mn = rate[ie].mean(0), rate[io].mean(0), rate[inn].mean(0)
    ve, vo = rate[ie].var(0), rate[io].var(0)
    t = (me - mo) / torch.sqrt(ve / len(ie) + vo / len(io) + 1e-9)
    return dict(me=me, mo=mo, mn=mn, en_neu=(me + EPS) / (mn + EPS), en_oth=(me + EPS) / (mo + EPS), t=t)


def pick(s, n=TOPN):
    ok = (s["en_neu"] >= 1.5) & (s["en_oth"] >= 1.5) & (s["me"] >= 0.01)
    score = torch.where(ok, s["t"], torch.full_like(s["t"], -1e9)).flatten()
    order = score.argsort(descending=True)
    L, E = s["t"].shape
    out = []
    for f in order[:n].tolist():
        if score[f] < -1e8:
            break
        out.append((f // E, f % E))
    return out, int(ok.sum())


def spearman(a, b):
    ra, rb = a.flatten().argsort().argsort().float(), b.flatten().argsort().argsort().float()
    ra, rb = ra - ra.mean(), rb - rb.mean()
    return float((ra * rb).sum() / (ra.norm() * rb.norm()))


sets = {t: load(t) for t in ["zh", "zh2", "en"]}
L, E = sets["zh"][1].shape[1:]
res = {"n_layers": L, "n_experts": E, "emotions": {}}
for e in EMOS:
    S = {t: stats(*sets[t], e) for t in sets}
    lab, rate = sets["zh"]
    ie = [i for i, l in enumerate(lab) if l == e]
    io = [i for i, l in enumerate(lab) if l in EMOS and l != e]
    inn = [i for i, l in enumerate(lab) if l == "中性"]
    half1 = ie[:10] + io[::2] + inn[::2]
    half2 = ie[10:] + io[1::2] + inn[1::2]
    S["zh_a"], S["zh_b"] = stats(lab, rate, e, half1), stats(lab, rate, e, half2)
    tops = {t: pick(S[t]) for t in S}
    # 和 11 种其他情绪比（只有 zh 有 12 种情绪）
    EM12 = sorted(set(lab) - {"中性"})
    io12 = [i for i, l in enumerate(lab) if l in EM12 and l != e]
    en_oth12 = (rate[ie].mean(0) + EPS) / (rate[io12].mean(0) + EPS)
    main = tops["zh"][0]
    rows = []
    for (l, x) in main:
        r = dict(layer=l + 1, expert=x, rate=round(float(S["zh"]["me"][l, x]), 4), rate_neu=round(float(S["zh"]["mn"][l, x]), 4),
                 enrich_neu=round(float(S["zh"]["en_neu"][l, x]), 2), enrich_oth=round(float(S["zh"]["en_oth"][l, x]), 2),
                 enrich_oth11=round(float(en_oth12[l, x]), 2), t=round(float(S["zh"]["t"][l, x]), 1))
        for t in ["zh2", "en"]:
            r[f"enrich_oth_{t}"] = round(float(S[t]["en_oth"][l, x]), 2)
            r[f"enrich_neu_{t}"] = round(float(S[t]["en_neu"][l, x]), 2)
        rows.append(r)
    lo = {t: torch.log(S[t]["en_oth"]) for t in S}
    stab = {}
    for a, b in [("zh_a", "zh_b"), ("zh", "zh2"), ("zh", "en"), ("zh2", "en")]:
        sa, sb = set(tops[a][0]), set(tops[b][0])
        stab[f"{a}~{b}"] = dict(overlap_top20=len(sa & sb), spearman=round(spearman(lo[a], lo[b]), 3),
                                pass_a=tops[a][1], pass_b=tops[b][1])
    # zh 前 20 名在 en / zh2 里的富集（对其他情绪）中位数
    for t in ["zh2", "en"]:
        v = torch.tensor([float(S[t]["en_oth"][l, x]) for l, x in main]) if main else torch.tensor([1.0])
        stab[f"zh_top20_in_{t}_median_enrich_oth"] = round(float(v.median()), 2)
        stab[f"zh_top20_in_{t}_frac_gt1.2"] = round(float((v > 1.2).float().mean()), 2)
    layer_hist = {}
    for (l, x) in tops["zh"][0]:
        layer_hist[l + 1] = layer_hist.get(l + 1, 0) + 1
    # 给消融用的长名单（前 128）
    long, _ = pick(S["zh"], 128)
    res["emotions"][e] = dict(top=rows, stability=stab, pass_zh=tops["zh"][1], layer_hist=layer_hist,
                              list128=[[l, x] for l, x in long],
                              top20_by_set={t: [[l + 1, x] for l, x in tops[t][0]] for t in ["zh2", "en", "zh_a", "zh_b"]})
    print(f"\n## {e}: 过门槛的 (层,专家) zh={tops['zh'][1]} zh2={tops['zh2'][1]} en={tops['en'][1]}")
    print("层号 专家 rate rate中性 富集/中性 富集/其他3 富集/其他11 t | zh2:富集/其他 en:富集/其他 en:富集/中性")
    for r in rows[:15]:
        print(f"L{r['layer']:2d} E{r['expert']:3d} {r['rate']:.3f} {r['rate_neu']:.3f} {r['enrich_neu']:5.2f} {r['enrich_oth']:5.2f} "
              f"{r['enrich_oth11']:5.2f} {r['t']:5.1f} | {r['enrich_oth_zh2']:5.2f} {r['enrich_oth_en']:5.2f} {r['enrich_neu_en']:5.2f}")
    print("稳定性:", json.dumps(stab, ensure_ascii=False))
    print("前20所在层:", dict(sorted(layer_hist.items())))

# 置换检验：打乱 zh 的情绪标签（只在四种情绪之间打乱）
lab, rate = sets["zh"]
rng = random.Random(0)
ie4 = [i for i, l in enumerate(lab) if l in EMOS]
null = []
for it in range(200):
    perm = [lab[i] for i in ie4]
    rng.shuffle(perm)
    lab2 = list(lab)
    for i, l in zip(ie4, perm):
        lab2[i] = l
    s = stats(lab2, rate, "难过")
    ok = (s["en_neu"] >= 1.5) & (s["en_oth"] >= 1.5) & (s["me"] >= 0.01)
    null.append((int(ok.sum()), float(s["t"][ok].max()) if ok.any() else 0.0))
null_n = sorted(n for n, _ in null)
null_t = sorted(t for _, t in null)
res["permutation"] = dict(pass_count_median=null_n[100], pass_count_p95=null_n[190], max_t_median=null_t[100], max_t_p95=null_t[190])
print("\n置换（打乱标签 200 次）：过门槛个数 中位", null_n[100], "95%", null_n[190], "| 最大 t 中位", round(null_t[100], 1), "95%", round(null_t[190], 1))
json.dump(res, open(f"{D}/experts.json", "w"), ensure_ascii=False, indent=1)
