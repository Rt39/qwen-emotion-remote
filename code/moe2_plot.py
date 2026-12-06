"""第二轮的图。用法: python moe2_plot.py contrib|ablate|boost（先跑 moe2_contrib_analyze.py / moe2_summ.py ablate|boost）"""
import os, sys, json
import matplotlib
matplotlib.use("Agg")
from common import setup_cjk_font
plt = setup_cjk_font()
from common import OUT, fig_dir
D = os.path.join(OUT, "moe2")
FIG = fig_dir()
C = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17"]
GRAY = "#8a8a8a"


def style(ax):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.spines["left"].set_color("#bbbbbb"); ax.spines["bottom"].set_color("#bbbbbb")
    ax.tick_params(colors="#555555", labelsize=8)
    ax.grid(axis="y", color="#eeeeee", lw=0.8)


what = sys.argv[1]
if what == "contrib":
    r = json.load(open(f"{D}/contrib_summary.json", encoding="utf-8"))
    fig, axs = plt.subplots(1, 2, figsize=(11, 4.2))
    ax = axs[0]
    xs = [1, 2, 5, 10, 20, 50, 100, 200, 500, 1000, 2000, 5000]
    for i, e in enumerate(["开心", "难过", "愤怒", "害怕"]):
        cv = r["emotions"][e]["conc_loc"]["curve"]
        ax.plot(xs[:len(cv)], cv, color=C[i], lw=2, marker="o", ms=4, label=e)
    ax.set_xscale("log"); ax.set_ylim(0, 1.02)
    ax.set_xlabel("按写入量排序的前 N 个 (层,专家)（共 10240 个）", fontsize=9)
    ax.set_ylabel("占全部正向写入的比例", fontsize=9)
    ax.set_title("情绪方向是谁写进去的：路由专家的累计份额", fontsize=10)
    ax.axhline(0.5, color=GRAY, lw=0.8, ls="--"); ax.axhline(0.8, color=GRAY, lw=0.8, ls="--")
    ax.legend(fontsize=8, frameon=False); style(ax)
    ax = axs[1]
    pl = r["emotions"]["开心"]["per_layer_loc"]
    L = list(range(1, 41))
    for i, (k, nm) in enumerate([("routed", "路由专家合计"), ("attn", "注意力"), ("shared", "共享专家")]):
        ax.plot(L, pl[k], color=C[i], lw=2, label=nm)
    for l in (14, 26):
        ax.axvline(l, color=GRAY, lw=0.8, ls=":")
    ax.text(14.3, ax.get_ylim()[1] * 0.92, "E18", fontsize=7, color=GRAY); ax.text(26.3, ax.get_ylim()[1] * 0.92, "E18", fontsize=7, color=GRAY)
    ax.set_xlabel("层", fontsize=9); ax.set_ylabel("开心故事减平均：写进该层开心方向的量", fontsize=9)
    ax.set_title("开心：每层各部分的直接写入（虚线 = 两个开心专家所在层）", fontsize=10)
    ax.legend(fontsize=8, frameon=False); style(ax)
    fig.tight_layout(); fig.savefig(f"{FIG}/moe2_contrib.png", dpi=150)
elif what == "ablate":
    r = json.load(open(f"{D}/ablate_summary.json", encoding="utf-8"))["conds"]
    fig, axs = plt.subplots(1, 2, figsize=(11, 4.2))
    base, neu = r["none"]["proj_zh2开心"], r["none"]["proj_中性"]
    L = list(range(1, 41))
    ax = axs[0]
    gap0 = [base[k] - neu[k] for k in range(41)]
    ok = [k for k in range(1, 41) if gap0[k] >= 0.05]
    for i, c in enumerate(["hap2", "hap20", "hap128", "hap1000"]):
        g = [(r[c]["proj_zh2开心"][k] - r[c]["proj_中性"][k]) / gap0[k] for k in ok]
        ax.plot(ok, g, color=C[i], lw=2, marker="o", ms=3, label=c)
    g = [(r["rand1000"]["proj_zh2开心"][k] - r["rand1000"]["proj_中性"][k]) / gap0[k] for k in ok]
    ax.plot(ok, g, color=GRAY, lw=1.5, ls="--", label="rand1000")
    ax.axhline(1, color="#333333", lw=1)
    ax.set_ylim(0, 1.5)
    ax.set_xlabel("层（只画不屏蔽时差距 ≥ 0.05 的层）", fontsize=9); ax.set_ylabel("（开心故事减中性文本）的开心投影，相对不屏蔽", fontsize=9)
    ax.set_title("屏蔽开心专家后，残差里的开心还剩多少（1 = 一点没少）", fontsize=10); ax.legend(fontsize=7, frameon=False); style(ax)
    ax = axs[1]
    conds = ["none", "hap2", "rand2", "hap20", "rand20", "hap128", "rand128", "hap1000", "rand1000"]
    tasks = [("推开心0.5", "推开心 c=0.5"), ("好事", "讲好事"), ("开心日记", "开心日记")]
    w = 0.26
    for j, (t, nm) in enumerate(tasks):
        v = [r[c]["gen"][t]["hit_开心"] / r[c]["gen"][t]["n"] for c in conds]
        ax.bar([i + (j - 1) * w for i in range(len(conds))], v, width=w - 0.03, color=C[j], label=nm)
    ax.set_xticks(range(len(conds))); ax.set_xticklabels(conds, fontsize=7, rotation=30)
    ax.set_ylabel("回答里出现开心类词的比例", fontsize=9); ax.set_ylim(0, 1.05)
    ax.set_title("她还说不说得出开心（各 24 条）", fontsize=10); ax.legend(fontsize=7, frameon=False); style(ax)
    fig.tight_layout(); fig.savefig(f"{FIG}/moe2_ablate_happy.png", dpi=150)
else:
    r = json.load(open(f"{D}/boost_summary.json", encoding="utf-8"))["conds"]
    fig, axs = plt.subplots(1, 2, figsize=(11, 4.2))
    L = list(range(1, 41))
    for ax, key, title, cs in [(axs[0], "proj_hap", "只加开心专家的路由 vs 推开心向量：中性文本上的开心投影",
                                 ["base", "推开心0.5", "推开心1.0", "hap2+8", "hap20+8", "hap128+4", "hap128+8"]),
                                (axs[1], "proj_sad", "只加难过专家的路由 vs 推难过向量：难过投影",
                                 ["base", "推难过0.5", "推难过1.0", "sad20+8", "sad128+4", "sad128+8"])]:
        for i, c in enumerate(cs):
            if c not in r:
                continue
            col = "#333333" if c == "base" else (C[i - 1] if not c.startswith("推") else GRAY)
            ls = "--" if c.startswith("推") else "-"
            ax.plot(L, r[c][key], color=col if not c.startswith("推") else ("#777777" if c.endswith("0.5") else "#333333"), lw=2, ls=ls, label=c)
        ax.set_xlabel("层", fontsize=9); ax.set_title(title, fontsize=10); ax.legend(fontsize=7, frameon=False); style(ax)
    fig.tight_layout(); fig.savefig(f"{FIG}/moe2_boost.png", dpi=150)
print("ok")
