"""分析 contrib.pt（CPU）。用法: python moe2_contrib_analyze.py  → O2/contrib_summary.json，并打印要点。
Δ(某部分) = 读情绪 e 故事时该部分在方向上的投影（token 均值）− 12 种情绪全部故事的平均。和 A 向量的定义一致，
所以 Δembed + Σ_层 (Δ注意力 + Δ共享专家 + Σ_专家 Δ专家) = A_fin(e) 在自己方向上的投影 = ‖A_fin(e)‖。"""
import os, sys, json, torch
sys.stdout.reconfigure(encoding="utf-8")
from common import OUT, find
O2 = os.path.join(OUT, "moe2")
EMOTIONS = ["开心", "难过", "害怕", "平静", "愤怒", "绝望", "期待", "孤独", "好奇", "羞愧", "安心", "怀念"]
E4 = ["开心", "难过", "愤怒", "害怕"]
d = torch.load(f"{O2}/contrib.pt", weights_only=True)
lab = d["labels"]
Cfin, Cloc, comp = d["Cfin"].float(), d["Cloc"].float(), d["comp"]
L, E = Cfin.shape[1], Cfin.shape[2]
EX = json.load(open(find("experts.json"), encoding="utf-8"))["emotions"]
a = torch.load(f"{OUT}/acts_zh.pt", weights_only=True)
rate = a["counts"] / a["ntok"][:, None, None].float()
alab = a["labels"]


def idx(cond):
    return [i for i, l in enumerate(lab) if cond(l)]


def spearman(x, y):
    rx, ry = x.flatten().argsort().argsort().float(), y.flatten().argsort().argsort().float()
    rx, ry = rx - rx.mean(), ry - ry.mean()
    return float((rx * ry).sum() / (rx.norm() * ry.norm()))


def route_t(e):
    ie = [i for i, l in enumerate(alab) if l == e]
    io = [i for i, l in enumerate(alab) if l in E4 and l != e]
    return (rate[ie].mean(0) - rate[io].mean(0)) / torch.sqrt(rate[ie].var(0) / len(ie) + rate[io].var(0) / len(io) + 1e-9), rate[ie].mean(0)


def conc(v):
    """v: 所有 (层,专家) 的 Δ。返回集中度指标。"""
    f = v.flatten()
    pos = f.clamp(min=0).sort(descending=True).values
    P, Nn, net = float(pos.sum()), float(f.clamp(max=0).sum()), float(f.sum())
    cs = pos.cumsum(0) / P
    k = lambda q: int((cs < q).sum()) + 1
    # 净贡献的前 k 名（按 Δ 从大到小）累计占"路由专家净总和"的比例
    top = f.sort(descending=True).values.cumsum(0)
    return dict(pos_sum=round(P, 3), neg_sum=round(Nn, 3), net=round(net, 3), k50=k(0.5), k80=k(0.8), k95=k(0.95),
                n_pos=int((f > 0).sum()), top2_of_net=round(float(top[1] / net), 3), top20_of_net=round(float(top[19] / net), 3),
                top128_of_net=round(float(top[127] / net), 3), top1000_of_net=round(float(top[999] / net), 3),
                curve=[round(float(cs[i]), 4) for i in [0, 1, 4, 9, 19, 49, 99, 199, 499, 999, 1999, 4999] if i < len(cs)])


def setsum(v, lst):
    return round(float(sum(v[l, x] for l, x in lst)), 4)


res = {"check": {}, "emotions": {}}
izh = idx(lambda l: l in EMOTIONS)
izh2 = idx(lambda l: l.startswith("zh2:") and l[4:] in E4)
for e in E4:
    ei = EMOTIONS.index(e)
    ie = idx(lambda l: l == e)
    ie2 = idx(lambda l: l == "zh2:" + e)
    D = lambda X, I, J: X[I].mean(0) - X[J].mean(0)
    dfin = D(Cfin[..., ei], ie, izh)       # L,E
    dloc = D(Cloc[..., ei], ie, izh)
    dfin2 = D(Cfin[..., ei], ie2, izh2)   # zh2 那批（4 种情绪之间比）
    dcomp = D(comp[..., ei], ie, izh)     # L,4,2
    demb = float(D(d["emb_fin"][:, ei], ie, izh))
    dfp = float(D(d["fin_proj"][:, ei], ie, izh))
    tot = demb + float(dcomp[:, 3, 1].sum())
    res["check"][e] = dict(A_norm=round(float(d["A_fin"][ei].norm()), 3), fin_proj_delta=round(dfp, 3), sum_parts=round(tot, 3),
                           routed_layer_sum=round(float(dcomp[:, 2, 1].sum()), 3), routed_expert_sum=round(float(dfin.sum()), 3))
    parts = dict(embed=round(demb, 3), attn=round(float(dcomp[:, 0, 1].sum()), 3), shared=round(float(dcomp[:, 1, 1].sum()), 3),
                 routed=round(float(dcomp[:, 2, 1].sum()), 3))
    parts_loc = dict(attn=round(float(dcomp[:, 0, 0].sum()), 3), shared=round(float(dcomp[:, 1, 0].sum()), 3),
                     routed=round(float(dcomp[:, 2, 0].sum()), 3))
    t, re_ = route_t(e)
    hl = [tuple(x) for x in EX[e]["list128"]]
    order = t.flatten().argsort(descending=True).tolist()
    big = [(f // E, f % E) for f in order[:1000]]
    topc = dfin.flatten().argsort(descending=True)[:20].tolist()
    topc = [(f // E, f % E) for f in topc]
    topc2 = dfin2.flatten().argsort(descending=True)[:20].tolist()
    topc2 = [(f // E, f % E) for f in topc2]
    res["emotions"][e] = dict(
        parts_fin=parts, parts_loc_sum=parts_loc,
        per_layer_fin=dict(attn=[round(float(x), 4) for x in dcomp[:, 0, 1]], shared=[round(float(x), 4) for x in dcomp[:, 1, 1]],
                           routed=[round(float(x), 4) for x in dcomp[:, 2, 1]]),
        per_layer_loc=dict(attn=[round(float(x), 4) for x in dcomp[:, 0, 0]], shared=[round(float(x), 4) for x in dcomp[:, 1, 0]],
                           routed=[round(float(x), 4) for x in dcomp[:, 2, 0]]),
        conc_fin=conc(dfin), conc_loc=conc(dloc),
        route_list_share_fin=dict(top2=setsum(dfin, hl[:2]), top20=setsum(dfin, hl[:20]), top128=setsum(dfin, hl), top1000_by_t=setsum(dfin, big)),
        route_list_share_loc=dict(top2=setsum(dloc, hl[:2]), top20=setsum(dloc, hl[:20]), top128=setsum(dloc, hl), top1000_by_t=setsum(dloc, big)),
        spearman_contrib_vs_route_t=round(spearman(dfin, t), 3),
        spearman_zh_vs_zh2=round(spearman(dfin, dfin2), 3), top20_overlap_zh_zh2=len(set(topc) & set(topc2)),
        top20_contrib=[dict(layer=l + 1, expert=x, d_fin=round(float(dfin[l, x]), 4), d_loc=round(float(dloc[l, x]), 4),
                            rate=round(float(re_[l, x]), 3), route_t=round(float(t[l, x]), 1), in_route_top128=(l, x) in hl)
                       for l, x in topc],
        top20_contrib_overlap_route_top128=sum((l, x) in hl for l, x in topc),
    )
    # 其他三种情绪的"路由名单"在 e 方向上写了多少（比如难过专家是不是在往"不开心"写）
    res["emotions"][e]["other_lists_on_this_dir"] = {o: setsum(dfin, [tuple(x) for x in EX[o]["list128"]]) for o in E4 if o != e}
    if e == "难过":
        # 第一轮的 sad1000（按 t 取前 1000）在各方向上的写入：解释"屏蔽难过反而更难过"
        res["sad1000_on_dirs"] = {o: setsum(D(Cfin[..., EMOTIONS.index(o)], idx(lambda l: l == "难过"), izh), big) for o in E4}

# 实验 4 局部方向
loc = d["loc"]
res["local"] = {}
for e in E4:
    x = loc[e]
    ok = (x["n_e"] >= 30) & (x["n_o"] >= 30)
    cl, cf, cm = x["cos_loc"][ok], x["cos_fin"][ok], x["cos_mean"][ok]
    ei = EMOTIONS.index(e)
    ca = x["cos_all_loc"][ok]  # n,12
    oth = torch.cat([ca[:, :ei], ca[:, ei + 1:]], 1)
    q = lambda v: [round(float(v.quantile(p)), 3) for p in (0.05, 0.25, 0.5, 0.75, 0.95)]
    hl = [tuple(y) for y in EX[e]["list128"]]
    r = dict(n_experts=int(ok.sum()), cos_loc_quantiles=q(cl), cos_fin_quantiles=q(cf), cos_other_emos_quantiles=q(oth.flatten()),
             cos_mean_output_quantiles=q(cm), frac_cos_gt_0p2=round(float((cl > 0.2).float().mean()), 3),
             frac_best_match_is_e=round(float((ca.argmax(1) == ei).float().mean()), 3),
             route_top20=[dict(layer=l + 1, expert=xx, n_e=int(x["n_e"][l, xx]), n_o=int(x["n_o"][l, xx]),
                               cos_loc=round(float(x["cos_loc"][l, xx]), 3), cos_fin=round(float(x["cos_fin"][l, xx]), 3),
                               best=EMOTIONS[int(x["cos_all_loc"][l, xx].argmax())]) for l, xx in hl[:20]])
    # 以 n_e 加权的平均
    w = x["n_e"][ok].float()
    r["cos_loc_weighted_by_n_e"] = round(float((cl * w).sum() / w.sum()), 3)
    res["local"][e] = r
if "vec_E18" in loc["开心"]:
    v = loc["开心"]["vec_E18"]
    a_, b_ = v[(13, 18)], v[(25, 18)]
    res["local"]["E18_L14_vs_L26_cos"] = round(float(a_ @ b_ / (a_.norm() * b_.norm())), 3)
json.dump(res, open(f"{O2}/contrib_summary.json", "w"), ensure_ascii=False, indent=1)
print(json.dumps(res["check"], ensure_ascii=False))
for e in E4:
    r = res["emotions"][e]
    c = r["conc_fin"]
    print(f"\n## {e}  各部分(最后一层方向) {r['parts_fin']}  局部方向逐层加总 {r['parts_loc_sum']}")
    print(f"路由专家: 正贡献和 {c['pos_sum']} 负 {c['neg_sum']} 净 {c['net']} | 正贡献 50%/80%/95% 要 {c['k50']}/{c['k80']}/{c['k95']} 个 (共 {c['n_pos']} 个为正)"
          f" | 前2/20/128/1000 占净 {c['top2_of_net']}/{c['top20_of_net']}/{c['top128_of_net']}/{c['top1000_of_net']}")
    print("路由名单(前2/20/128/t前1000)的写入", r["route_list_share_fin"], "| 贡献 vs 路由 t 的 Spearman", r["spearman_contrib_vs_route_t"],
          "| zh vs zh2 Spearman", r["spearman_zh_vs_zh2"], "前20重合", r["top20_overlap_zh_zh2"], "| 前20贡献者里在路由名单的", r["top20_contrib_overlap_route_top128"])
    print("其他情绪的名单在这个方向上", r["other_lists_on_this_dir"])
    for t_ in r["top20_contrib"][:10]:
        print("  ", t_)
print("\nsad1000 在各方向:", res.get("sad1000_on_dirs"))
for e in E4:
    r = res["local"][e]
    print(f"\n局部 {e}: n={r['n_experts']} cos_loc 分位 {r['cos_loc_quantiles']} 加权 {r['cos_loc_weighted_by_n_e']} | 和别的情绪 {r['cos_other_emos_quantiles']}"
          f" | 平时输出 {r['cos_mean_output_quantiles']} | >0.2 的比例 {r['frac_cos_gt_0p2']} | 最像自己情绪的比例 {r['frac_best_match_is_e']}")
    for t_ in r["route_top20"][:6]:
        print("  ", t_)
print("E18 两层局部方向余弦", res["local"].get("E18_L14_vs_L26_cos"))
