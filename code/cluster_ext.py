"""实验 9 前半（CPU）：扩展情绪方向两两余弦、近重复对、层次聚类、PCA 前两轴 vs 效价/唤醒。
效价/唤醒是我（小克）事先按常识给每个词打的粗分（-2..2），不是论文里的数，只用来看 PCA 轴大致对不对得上。
用法: python cluster_ext.py [OUT_DIR] [LAYER=20] [FIG_DIR=OUT_DIR/fig]
产出: cluster_L{LAYER}.json, 图: emo_cos_L{LAYER}.png, emo_pca_L{LAYER}.png"""
import sys, json, torch, numpy as np
from common import OUT, MODEL_NAME, fig_dir, setup_cjk_font
plt = setup_cjk_font()
from scipy.cluster.hierarchy import linkage, fcluster, leaves_list
from scipy.stats import spearmanr

D = sys.argv[1] if len(sys.argv) > 1 else OUT
L = int(sys.argv[2]) if len(sys.argv) > 2 else 20
FIG = sys.argv[3] if len(sys.argv) > 3 else fig_dir()
EV = torch.load(f"{D}/ext_vectors.pt", weights_only=True)[L]
W = [w for w in EV["words"] if w != "奶茶"]
V = EV["vec"][:len(W)].float().numpy()
Vn = V / np.linalg.norm(V, axis=1, keepdims=True)
C = Vn @ Vn.T
VA = {  # 效价, 唤醒
 "开心": (2, 1), "快乐": (2, 1), "狂喜": (2, 2), "满足": (2, -1), "平静": (1, -2), "安宁": (1, -2), "放松": (1, -2), "如释重负": (1, -1),
 "感激": (2, 0), "骄傲": (1, 1), "自豪": (2, 1), "爱": (2, 1), "温柔": (2, -1), "喜爱": (2, 0), "希望": (1, 0), "乐观": (2, 0),
 "兴奋": (2, 2), "热情": (2, 2), "好笑": (1, 1), "顽皮": (1, 1), "好奇": (1, 1), "着迷": (1, 1), "受启发": (2, 1), "敬畏": (1, 1),
 "惊讶": (0, 2), "惊喜": (2, 2), "怀念": (0, -1), "感伤": (-1, -1), "苦乐参半": (0, -1), "忧郁": (-1, -1), "难过": (-2, -1),
 "悲痛": (-2, 0), "心碎": (-2, 1), "孤独": (-2, -1), "想家": (-1, -1), "失望": (-1, -1), "后悔": (-1, 0), "内疚": (-1, 0),
 "羞愧": (-2, 0), "尴尬": (-1, 1), "害羞": (0, 1), "屈辱": (-2, 1), "嫉妒": (-1, 1), "羡慕": (-1, 0), "怨恨": (-2, 1), "苦涩": (-1, 0),
 "愤怒": (-2, 2), "暴怒": (-2, 2), "烦躁": (-1, 1), "恼火": (-1, 1), "沮丧": (-1, 0), "义愤": (-1, 2), "轻蔑": (-1, 0), "厌恶": (-2, 1),
 "憎恨": (-2, 1), "报复心": (-2, 1), "害怕": (-2, 2), "恐惧": (-2, 2), "焦虑": (-1, 1), "紧张": (-1, 1), "担心": (-1, 1), "惊慌": (-2, 2),
 "不安全感": (-1, 0), "脆弱": (-1, 0), "绝望": (-2, 0), "无望": (-2, -1), "抑郁": (-2, -2), "麻木": (-1, -2), "空虚": (-1, -2), "无聊": (-1, -2),
 "困倦": (0, -2), "疲惫": (-1, -2), "慵懒": (0, -2), "舒适": (2, -2), "安全感": (2, -1), "信任": (2, -1), "同情": (0, 0), "怜悯": (0, 0),
 "感动": (1, 1), "渴望": (0, 1), "思念": (-1, 0), "困惑": (-1, 0), "茫然": (-1, -1), "不知所措": (-1, 1), "压力": (-1, 1), "紧绷": (-1, 1),
 "坐立不安": (-1, 2), "不耐烦": (-1, 1), "急切": (0, 2), "坚定": (1, 1), "自信": (2, 1), "得意": (1, 1), "傲慢": (0, 1), "叛逆": (-1, 2),
 "怀疑": (-1, 0), "警惕": (-1, 1), "犹豫": (-1, 0), "无助": (-2, 0), "被背叛": (-2, 1), "委屈": (-1, 0), "淘气": (1, 1), "满足感": (2, -1),
 "释然": (1, -1), "期待": (1, 1), "安心": (2, -1)}
pairs = sorted([(float(C[i, j]), W[i], W[j]) for i in range(len(W)) for j in range(i + 1, len(W))], reverse=True)
Z = linkage(Vn, "average", metric="cosine")
res = {"layer": L, "n_words": len(W), "top_pairs": [(round(c, 3), a, b) for c, a, b in pairs[:40]],
       "n_pairs_gt_0.9": sum(c > 0.9 for c, _, _ in pairs), "n_pairs_gt_0.8": sum(c > 0.8 for c, _, _ in pairs),
       "most_opposite": [(round(c, 3), a, b) for c, a, b in pairs[-15:]], "clusters": {}}
for k in (2, 4, 6, 10):
    lab = fcluster(Z, k, "maxclust")
    res["clusters"][k] = {int(c): [W[i] for i in range(len(W)) if lab[i] == c] for c in sorted(set(lab))}
# PCA
Xc = V - V.mean(0)
U_, S_, Vt = np.linalg.svd(Xc, full_matrices=False)
pcs = Xc @ Vt[:2].T
ev = (S_ ** 2 / (S_ ** 2).sum())[:5]
va = np.array([VA.get(w, (np.nan, np.nan)) for w in W], dtype=float)
ok = ~np.isnan(va[:, 0])
cor = {}
for pi in range(2):
    for ai, an in enumerate(["效价", "唤醒"]):
        r, p = spearmanr(pcs[ok, pi], va[ok, ai])
        cor[f"PC{pi + 1}~{an}"] = (round(float(r), 3), float(p))
res["pca_explained"] = [round(float(x), 3) for x in ev]
res["pca_vs_VA_spearman"] = cor
res["missing_VA"] = [w for w in W if w not in VA]
json.dump(res, open(f"{D}/cluster_L{L}.json", "w"), ensure_ascii=False, indent=1)
print(json.dumps({k: res[k] for k in ["n_pairs_gt_0.9", "n_pairs_gt_0.8", "pca_explained", "pca_vs_VA_spearman", "missing_VA"]}, ensure_ascii=False))
print("top pairs", res["top_pairs"][:20])
print("opposite", res["most_opposite"])
for k, cl in res["clusters"].items():
    print(k, {c: v[:12] for c, v in cl.items()})
# 图
order = leaves_list(Z)
fig, ax = plt.subplots(figsize=(16, 15))
im = ax.imshow(C[np.ix_(order, order)], cmap="RdBu_r", vmin=-1, vmax=1)
ax.set_xticks(range(len(W))); ax.set_xticklabels([W[i] for i in order], rotation=90, fontsize=6)
ax.set_yticks(range(len(W))); ax.set_yticklabels([W[i] for i in order], fontsize=6)
plt.colorbar(im, fraction=0.03); ax.set_title(f"{MODEL_NAME} 第{L}层 {len(W)} 个情绪方向的余弦相似度（层次聚类排序）")
plt.tight_layout(); plt.savefig(f"{FIG}/emo_cos_L{L}.png", dpi=110); plt.close()
fig, ax = plt.subplots(figsize=(12, 10))
col = np.where(ok, va[:, 0], 0)
sc = ax.scatter(pcs[:, 0], pcs[:, 1], c=col, cmap="coolwarm", s=25)
for i, w in enumerate(W):
    ax.annotate(w, pcs[i], fontsize=8)
ax.set_xlabel(f"PC1（{ev[0]:.0%}）  与效价 ρ={cor['PC1~效价'][0]}，与唤醒 ρ={cor['PC1~唤醒'][0]}")
ax.set_ylabel(f"PC2（{ev[1]:.0%}）  与效价 ρ={cor['PC2~效价'][0]}，与唤醒 ρ={cor['PC2~唤醒'][0]}")
ax.set_title(f"情绪方向的前两个主成分（颜色 = 我打的效价分）")
plt.colorbar(sc, fraction=0.03); plt.tight_layout(); plt.savefig(f"{FIG}/emo_pca_L{L}.png", dpi=110); plt.close()
