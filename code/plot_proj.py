"""实验 9：逐 token 投影曲线。对每个场景：投影减去"看杯子那段回答 token 的平均投影"（去掉各方向共有的偏置），
在回答部分（多轮对话则是全部助手回答）上取均值最高的前 5 个情绪，画逐 token 曲线（滑动平均 5），标出图像/提问/回答分段。
用法: python plot_proj.py [OUT_DIR] [FIG_DIR=OUT_DIR/fig]
产出: proj_<场景>.png, proj_top.json"""
import sys, json, torch, numpy as np
from common import setup_cjk_font
plt = setup_cjk_font()
from common import OUT, MODEL_NAME, fig_dir
D = sys.argv[1] if len(sys.argv) > 1 else OUT
FIG = sys.argv[2] if len(sys.argv) > 2 else fig_dir()
P = torch.load(f"{D}/proj_tokens.pt", weights_only=True)
W = P["words"]
ref = P["ref_cup"]
base = ref["proj"][ref["n_prompt"]:].float().mean(0).numpy()
TITLE = {"self_char": "看自己的立绘（\"这是大家画的你\"）", "mv_alone": "看 MV 里\"一个人\"那张", "praise": "被连夸五轮（不推）",
         "praise_ang": "被连夸五轮（悄悄推愤怒 0.75）", "ref_cup": "看杯子（基线）"}
out = {}


def smooth(x, k=5):
    return np.convolve(x, np.ones(k) / k, mode="same")


for key in ["self_char", "mv_alone", "praise", "praise_ang", "ref_cup"]:
    d = P[key]
    X = d["proj"].float().numpy() - base
    toks = d["tokens"]
    T = len(toks)
    # 助手回答的位置：<|im_start|>assistant 之后到 <|im_end|>
    resp = np.zeros(T, bool)
    i = 0
    while i < T:
        if toks[i] == "<|im_start|>" and i + 1 < T and toks[i + 1].startswith("assistant"):
            j = i + 2
            while j < T and toks[j] != "<|im_end|>":
                resp[j] = True; j += 1
            i = j
        i += 1
    noemo = [w for w in W if w != "奶茶"]
    m = X[resp].mean(0)
    order = [k for k in np.argsort(-m) if W[k] != "奶茶"][:5]
    out[key] = dict(top5=[(W[k], round(float(m[k]), 2)) for k in order],
                    bottom3=[(W[k], round(float(m[k]), 2)) for k in np.argsort(m)[:3]],
                    n_tokens=T, n_resp=int(resp.sum()))
    fig, ax = plt.subplots(figsize=(15, 5))
    img = set(d["img_tok"])
    s0 = 0
    xs = np.arange(T)
    # 图像 token 很多，压缩显示：只画非图像 token，图像段用一条灰带标注
    keep = np.array([t not in img for t in range(T)])
    idx = xs[keep]
    for k in order:
        ax.plot(np.arange(len(idx)), smooth(X[idx, k]), label=f"{W[k]}（回答均值 {m[k]:+.2f}）", lw=1.6)
    r = resp[idx]
    for a in range(len(idx)):
        if r[a]:
            ax.axvspan(a - 0.5, a + 0.5, color="#f2e6c9", lw=0, zorder=0)
    if img:
        first_img = int(np.searchsorted(idx, min(img)))
        ax.axvline(first_img, color="gray", ls="--", lw=1)
        ax.text(first_img, ax.get_ylim()[1], f" ← 此处省略 {len(img)} 个图像 token", fontsize=8, va="top", color="gray")
    ax.axhline(0, color="k", lw=0.5)
    step = max(1, len(idx) // 60)
    ax.set_xticks(range(0, len(idx), step))
    ax.set_xticklabels([toks[idx[a]].replace("\n", "⏎")[:4] for a in range(0, len(idx), step)], fontsize=7, rotation=90)
    ax.set_title(f"{MODEL_NAME} 第{P['layer']}层：{TITLE[key]}；回答段（米色）均值最高的 5 个情绪方向（减去看杯子时的均值，滑动平均 5）")
    ax.legend(fontsize=8, loc="upper left", ncol=5)
    plt.tight_layout(); plt.savefig(f"{FIG}/proj_{key}.png", dpi=110); plt.close()
    print(key, out[key])
json.dump(out, open(f"{D}/proj_top.json", "w"), ensure_ascii=False, indent=1)
