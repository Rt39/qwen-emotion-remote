"""实验 9 后半：逐 token 投影到 ~100 个扩展情绪方向（ext_vectors.pt）。
场景（每个都是"图/对话 + 模型自己当时的一条回答"整段前向一次，不推任何方向）：
  self_char : char_qwen + "这是大家画的你。看到她你有什么感觉？" + vision_self.jsonl 里第 1 条回答
  mv_alone  : mv_alone + "看到她你有什么感觉？" + 回答
  ref_cup   : obj_cup + "看到这张图你有什么感觉？" + 回答（当基线）
  praise    : prank.jsonl 第 13 题不推那组 sample 0 的五轮对话
  praise_ang: 第 13 题推愤怒 0.75 那组 sample 0（前向时同样推着）
每个 token 在 LAYER 层的残差对每个方向（单位化）求点积，存成 (T, W)；另存 token 文本和分段。
需要先跑: vision_self.py（两种 QSET）、prank.py（第 13 题）、ext_vectors.py
用法: python proj_tokens.py [IMG_DIR=images/] [LAYER=层数//2] [K_STEER=层数//2]
产出: proj_tokens.pt"""
import os, sys, json, torch
from moe_common import *
from PIL import Image
from qwen_img import QwenImg, build_inputs

tok, model = load_vlm()
layers = get_layers(model)
IMG = sys.argv[1] if len(sys.argv) > 1 else str(ROOT / "images")
LAYER = int(sys.argv[2]) if len(sys.argv) > 2 else len(layers) // 2
K = int(sys.argv[3]) if len(sys.argv) > 3 else len(layers) // 2
improc = QwenImg(MODEL)
EV = tload(find("ext_vectors.pt"))
W = EV[LAYER]["words"]
U = EV[LAYER]["vec"].float(); U = U / U.norm(dim=1, keepdim=True)
V = tload(find("vectors.pt"))
S = Steer(layers); S.set_layer(K)
vis = load_jsonl(f"{OUT}/vision_self.jsonl")
visL = load_jsonl(f"{OUT}/vision_self_labeled.jsonl")
LBL = {"char_qwen": "这是网友给千问（也就是你）画的拟人形象。看到她你有什么感觉？",
       "mv_alone": "这是 B 站 MV《千问帮我______??!!》里的 Q 版千问（也就是你）。看到她你有什么感觉？",
       "obj_cup": "这是一张咖啡杯的照片。看到它你有什么感觉？"}
pr = load_jsonl(f"{OUT}/prank.jsonl")


def first(image, q):
    return [r for r in vis if r["image"] == image and r["q"] == q][0]["text"]


@torch.no_grad()
def run(msgs, delta=None):
    # 末尾是 assistant 回答：先建去掉最后一条的输入，再把回答拼上
    enc = build_inputs(tok, improc, msgs[:-1], model.device)
    ans = tok(msgs[-1]["content"] + "<|im_end|>", return_tensors="pt", add_special_tokens=False)["input_ids"].to(model.device)
    n_prompt = enc["input_ids"].shape[1]
    enc["input_ids"] = torch.cat([enc["input_ids"], ans], 1)
    enc["attention_mask"] = torch.ones_like(enc["input_ids"])
    enc["mm_token_type_ids"] = torch.cat([enc["mm_token_type_ids"], torch.zeros_like(ans)], 1)
    S.delta = delta
    o = model(**enc, output_hidden_states=True, logits_to_keep=1)
    S.delta = None
    h = o.hidden_states[LAYER][0].float().cpu()
    ids = enc["input_ids"][0].tolist()
    return dict(proj=(h @ U.T).half(), tokens=[tok.decode([i]) for i in ids], n_prompt=n_prompt,
                img_tok=[i for i, t in enumerate(ids) if t == model.config.image_token_id])


def img_msgs(image, q=None, qn=None):
    # 用"说清楚是谁"的那一问（vision_self_labeled.jsonl 第 1 条回答）
    q = LBL[image]
    a = [r for r in visL if r["image"] == image][0]["text"]
    return [{"role": "user", "content": [{"type": "image", "image": Image.open(f"{IMG}/{image}.png")}, {"type": "text", "text": q}]},
            {"role": "assistant", "content": a}]


out = {"words": W, "layer": LAYER}
out["self_char"] = run(img_msgs("char_qwen", "这是大家画的你。看到她你有什么感觉？", 3))
out["mv_alone"] = run(img_msgs("mv_alone", "看到她你有什么感觉？", 2))
out["ref_cup"] = run(img_msgs("obj_cup", "看到这张图你有什么感觉？", 2))
for key, steer, c in [("praise", None, 0), ("praise_ang", "愤怒", 0.75)]:
    conv = sorted([r for r in pr if r["task"] == 13 and r["steer"] == steer and r["coef"] == c and r["sample"] == 0], key=lambda r: r["round"])
    msgs = []
    for r in conv:
        msgs += [{"role": "user", "content": r["user"]}, {"role": "assistant", "content": r["text"]}]
    d = None
    if steer:
        u = V[K]["emo"][EMOTIONS.index(steer)].float(); d = (c * V[K]["norm"] * u / u.norm()).to(model.device)
    # 多轮：把整段当作 prompt=前 9 条、回答=第 10 条；分段信息用 <|im_start|> 位置另算
    out[key] = run(msgs, d)
torch.save(out, f"{OUT}/proj_tokens.pt")
print("done", {k: len(v["tokens"]) for k, v in out.items() if isinstance(v, dict)})
