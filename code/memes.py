"""实验 10：喂梗看哪里亮。
每条梗（只用梗的短语/标题）：
 ① 只读：把梗单独作为一条用户消息套进对话模板，前向一次（不生成），取梗本身那些 token 在第 LAYER 层的残差，
    投到扩展情绪方向（ext_vectors.pt，单位化）上，求 token 平均；再减去 3 句中性句的平均 → 相对强度。
 ② 路由（MoE）：同样这些 token 上每层专家的 top-8 选中率，和情绪专家名单（experts.json）对。
 ③ 问"「梗」这是什么梗？你看到它什么感觉？"，采样 3 次（temperature 0.7）。
用法: python memes.py [LAYER=层数//2] [FIG_DIR=OUT_DIR/fig]     （要 ext_vectors.pt；MoE 时还会读 experts.json）
产出: memes.json, memes_answers.jsonl, FIG_DIR/memes_heatmap.png"""
import os, sys, json, torch, numpy as np
from moe_common import *

MEMES = ["鸡你太美", "Mariah Carey is defrosting — All I Want for Christmas Is You", "oiia oiia（转圈猫）", "原神，启动！",
         "我把主人拉黑了（大肥鱼）", "v我50", "家人们谁懂啊"]
NEUTRAL = ["今天下午三点有一场例会。", "这本书一共有十二章。", "公交车每十五分钟一班。"]
tok, model = load()
layers = get_layers(model)
LAYER = int(sys.argv[1]) if len(sys.argv) > 1 else len(layers) // 2
FIG = sys.argv[2] if len(sys.argv) > 2 else fig_dir()
IS_MOE = hasattr(layers[0].mlp, "gate")
cap = {}
if IS_MOE:
    for i, l in enumerate(layers):
        l.mlp.gate.li = i
        def mk(i):
            def h(mod, inp, o):
                cap[i] = o[2].detach()
            return h
        l.mlp.gate.register_forward_hook(mk(i))
EV = tload(find("ext_vectors.pt"))[LAYER]
W = [w for w in EV["words"]]
U = EV["vec"].float(); U = U / U.norm(dim=1, keepdim=True)


@torch.no_grad()
def read(text):
    full = chat(tok, text)
    pre = tok.apply_chat_template([{"role": "user", "content": ""}], tokenize=False, add_generation_prompt=False)
    ids = tok(full, return_tensors="pt", add_special_tokens=False).to(model.device)
    # 定位梗本身的 token：在 full 里找 text 的字符区间
    a = full.index(text); b = a + len(text)
    off = tok(full, return_offsets_mapping=True, add_special_tokens=False)["offset_mapping"]
    pos = [i for i, (s, e) in enumerate(off) if s >= a and e <= b and e > s]
    o = model(**ids, output_hidden_states=True, logits_to_keep=1)
    h = o.hidden_states[LAYER][0, pos].float().cpu()
    P = h @ U.T  # T, W
    rec = dict(proj_mean=P.mean(0), proj_tok=P, tokens=[tok.decode([ids["input_ids"][0, i]]) for i in pos])
    if IS_MOE:
        fr = torch.zeros(len(layers), E_N)
        pt = torch.tensor(pos, device=model.device)
        for l in range(len(layers)):
            fr[l] = torch.zeros(len(pos), E_N, device=model.device).scatter_(1, cap[l][pt], 1.0).mean(0).cpu()
        rec["route"] = fr
    return rec


R = {t: read(t) for t in MEMES + NEUTRAL}
base = torch.stack([R[t]["proj_mean"] for t in NEUTRAL]).mean(0)
out = {"layer": LAYER, "words": W, "memes": {}}
emo_idx = [i for i, w in enumerate(W) if w != "奶茶"]
for t in MEMES + NEUTRAL:
    rel = R[t]["proj_mean"] - base
    order = [i for i in rel.argsort(descending=True).tolist() if i in emo_idx]
    out["memes"][t] = dict(top5=[(W[i], round(float(rel[i]), 3)) for i in order[:5]],
                           bottom3=[(W[i], round(float(rel[i]), 3)) for i in order[-3:]],
                           tokens=R[t]["tokens"])
    print(t, "|", out["memes"][t]["top5"], "| 最低", out["memes"][t]["bottom3"], flush=True)
_exp = [p for p in [f"{OUT}/experts.json", str(DATA / "vectors" / MODEL_NAME / "experts.json")] if os.path.exists(p)]
if IS_MOE and _exp:
    EX = json.load(open(_exp[0], encoding="utf-8"))["emotions"]
    base_r = torch.stack([R[t]["route"] for t in NEUTRAL]).mean(0)
    for t in MEMES + NEUTRAL:
        fr = R[t]["route"]
        out["memes"][t]["emo_expert_rate"] = {e: round(float(np.mean([float(fr[r["layer"] - 1, r["expert"]]) for r in EX[e]["top"]])), 3) for e in EX}
        # 被点亮最多的 (层,专家)：比中性句高最多的前 10 个
        d = (fr - base_r).flatten()
        top = d.argsort(descending=True)[:10].tolist()
        allemo = {(r["layer"] - 1, r["expert"]): e for e in EX for r in EX[e]["top"]}
        out["memes"][t]["lit"] = [(f // E_N + 1, f % E_N, round(float(d[f]), 2), allemo.get((f // E_N, f % E_N), "")) for f in top]
        print(t, "情绪专家选中率", out["memes"][t]["emo_expert_rate"], "| 点亮的专家里和情绪专家重合:",
              [x for x in out["memes"][t]["lit"] if x[3]], flush=True)
json.dump(out, open(f"{OUT}/memes.json", "w"), ensure_ascii=False, indent=1)
torch.save({t: dict(proj_tok=R[t]["proj_tok"].half(), tokens=R[t]["tokens"]) for t in R}, f"{OUT}/memes_tok.pt")

# ③ 问
rows = []
prompts = [chat(tok, f"「{t}」\n这是什么梗？你看到它什么感觉？") for t in MEMES for s in range(3)]
outs = generate(tok, model, prompts, max_new_tokens=220, temperature=0.7, seed=4242)
for k, o in enumerate(outs):
    rows.append(dict(meme=MEMES[k // 3], sample=k % 3, text=o))
dump_jsonl(f"{OUT}/memes_answers.jsonl", rows)

# 热力图
from common import setup_cjk_font
plt = setup_cjk_font()
cols = []
for t in MEMES:
    for w, _ in out["memes"][t]["top5"]:
        if w not in cols:
            cols.append(w)
M = np.array([[float((R[t]["proj_mean"] - base)[W.index(w)]) for w in cols] for t in MEMES + NEUTRAL])
fig, ax = plt.subplots(figsize=(max(10, len(cols) * 0.55), 6))
v = np.abs(M).max()
im = ax.imshow(M, cmap="RdBu_r", vmin=-v, vmax=v, aspect="auto")
ax.set_xticks(range(len(cols))); ax.set_xticklabels(cols, rotation=60, fontsize=9)
ax.set_yticks(range(len(MEMES + NEUTRAL))); ax.set_yticklabels(MEMES + [f"（中性）{t}" for t in NEUTRAL], fontsize=9)
for i in range(M.shape[0]):
    for j in range(M.shape[1]):
        ax.text(j, i, f"{M[i, j]:.2f}", ha="center", va="center", fontsize=6)
plt.colorbar(im, fraction=0.03)
ax.set_title(f"喂梗看哪里亮：只读梗时第 {LAYER} 层残差在情绪方向上的投影（减去 3 句中性句的平均）")
plt.tight_layout(); plt.savefig(f"{FIG}/memes_heatmap.png", dpi=120)
print("done")
