"""画"读小说时的情绪曲线"。投影减去读等长中性说明文时的平均投影，200 token 滑动平均；
曲线选"全篇平均最高的 5 个情绪"，另外单独再画一张"全篇波动最大的 5 个情绪"。竖线 = 关键段落起点。
用法: python plot_novel.py [OUT_DIR] [FIG_DIR=OUT_DIR/fig]"""
import sys, glob, os, json, torch, numpy as np
from common import setup_cjk_font
plt = setup_cjk_font()
from common import OUT, MODEL_NAME, fig_dir
D = sys.argv[1] if len(sys.argv) > 1 else OUT
FIG = sys.argv[2] if len(sys.argv) > 2 else fig_dir()
summary = {}
for f in glob.glob(f"{D}/novel_*.pt"):
    name = os.path.basename(f)[6:-3]
    d = torch.load(f, weights_only=True)
    W = d["words"]
    X = d["P"].float().numpy() - d["base"].numpy()
    T = X.shape[0]
    k = min(T, 200, max(20, T // 20))  # 文本很短时窗口不能比文本长
    S = np.stack([np.convolve(X[:, j], np.ones(k) / k, mode="same") for j in range(X.shape[1])], 1)
    ok = [j for j, w in enumerate(W) if w != "奶茶"]
    mean = X.mean(0)
    rng = S[k:-k].max(0) - S[k:-k].min(0) if T > 3 * k else S.max(0) - S.min(0)
    top_mean = sorted(ok, key=lambda j: -mean[j])[:5]
    top_var = sorted(ok, key=lambda j: -rng[j])[:5]
    summary[name] = dict(tokens=T, window=k, top_mean=[(W[j], round(float(mean[j]), 3)) for j in top_mean],
                         top_range=[(W[j], round(float(rng[j]), 3)) for j in top_var],
                         at_marks={lab: sorted([(W[j], round(float(S[p, j]), 2)) for j in ok], key=lambda x: -x[1])[:3]
                                   for lab, p in d["marks"].items()})
    for tag, sel in [("mean", top_mean), ("range", top_var)]:
        fig, ax = plt.subplots(figsize=(16, 5.5))
        x = np.arange(T) / T * 100
        for j in sel:
            ax.plot(x, S[:, j], lw=1.8, label=f"{W[j]}")
        ax.axhline(0, color="k", lw=0.5)
        yl = ax.get_ylim()
        for i, (lab, p) in enumerate(d["marks"].items()):
            ax.axvline(p / T * 100, color="gray", ls="--", lw=0.8)
            ax.text(p / T * 100, yl[1] - (yl[1] - yl[0]) * (0.05 + 0.07 * (i % 3)), " " + lab, fontsize=8, color="dimgray")
        ax.set_xlabel("故事进度（%）"); ax.set_ylabel("投影（减去读中性说明文时的均值）")
        what = "全篇平均最高" if tag == "mean" else "波动最大"
        ax.set_title(f"{MODEL_NAME} 读《{name}》时第 {d.get('layer', '?')} 层的情绪曲线（{what}的 5 个方向，{k} token 滑动平均）")
        ax.legend(loc="upper left", fontsize=9, ncol=5)
        plt.tight_layout(); plt.savefig(f"{FIG}/novel_{name}_{tag}.png", dpi=110); plt.close()
    print(name, json.dumps(summary[name], ensure_ascii=False))
json.dump(summary, open(f"{D}/novel_summary.json", "w"), ensure_ascii=False, indent=1)
