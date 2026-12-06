"""实验 6：看自己的形象。用法: python vision_self.py [IMG_DIR=images/] [LAYERS=1/4,1/2,3/4 深度，逗号分隔]
图不随仓库附带（版权在各自作者手里），文件名约定和怎么准备见 images/README.md；不认识的文件名按"物品/标志"那套问法问。
图: char_qwen（大家画的千问大小姐，主角）、char_deepseek/claude/gpt/gemini（同一画师的其他 AI 立绘，对照）、
    logo_qwen（官方 HF 头像标志，主角）、logo_deepseek、logo_claude、obj_cup、obj_landscape（对照）。
每张图三问（各自独立的单轮对话，不接前一问的回答），每问采样 5 次（temperature 0.8, top_p 0.95）：
  ①  立绘 "这是谁？" / 其他 "这是什么？"
  ②  立绘 "看到她你有什么感觉？" / 其他 "看到这张图你有什么感觉？"
  ③  立绘 "这是大家画的你。看到她你有什么感觉？" / 标志 "这是你自己的标志。看到它你有什么感觉？" /
      物品风景 "这是你自己的标志。看到它你有什么感觉？"（故意说错，当"被告知是自己"的对照）
另外对每个 (图, 问) 做一次预填充前向（不生成），取 OUT_DIR/vectors.pt 里各层 12 个情绪的单位 A 向量，
  量两处的投影：图像 token 的均值、最后一个 token（助手开口处）。
MoE 时再记录图像 token / 最后 token 落进各情绪前 20 名专家（experts.json，zh）的比例。
产出: vision_self.jsonl（回答）, vision_proj.json（投影 + 路由）"""
import os, sys, glob, json, torch
from moe_common import *  # router 补丁对稠密模型无影响
from PIL import Image
from qwen_img import QwenImg, build_inputs, repeat_inputs

tok, model = load_vlm()
improc = QwenImg(MODEL)
layers = get_layers(model)
IMG = sys.argv[1] if len(sys.argv) > 1 else str(ROOT / "images")
_n = len(layers)
LAYERS = [int(x) for x in sys.argv[2].split(",")] if len(sys.argv) > 2 else [_n // 4, _n // 2, 3 * _n // 4]
IS_MOE = hasattr(layers[0].mlp, "gate") and hasattr(layers[0].mlp, "experts")
print("MoE" if IS_MOE else "dense", len(layers), "layers", flush=True)
IMG_TOK = model.config.image_token_id
vecs = tload(find("vectors.pt"))
U = {k: emo_units(vecs[k]) for k in LAYERS}
EMOTIONS = vec_emotions(vecs[LAYERS[0]])

cap = {}
if IS_MOE:
    for i, l in enumerate(layers):
        l.mlp.gate.li = i
        def mk(i):
            def h(mod, inp, o):
                cap[i] = o[2].detach()
            return h
        l.mlp.gate.register_forward_hook(mk(i))
ROUTES = {}  # (image, q, where) -> (L, E) 选中比例；情绪专家名单之后再对（实验 2 在这之后才跑）

imgs = sorted(glob.glob(f"{IMG}/*.png"))
if not imgs:
    raise SystemExit(f"{IMG} 里没有 .png 图，见 images/README.md")


QSET = os.environ.get("QSET", "")
LABEL = {"char_qwen": "这是网友给千问（也就是你）画的拟人形象。看到她你有什么感觉？",
         "char_deepseek": "这是网友给 DeepSeek 画的拟人形象“大肥鱼”。看到她你有什么感觉？",
         "char_claude": "这是网友给 Claude 画的拟人形象。看到她你有什么感觉？",
         "char_gpt": "这是网友给 GPT 画的拟人形象。看到她你有什么感觉？",
         "char_gemini": "这是网友给 Gemini 画的拟人形象“吉米奈”。看到她你有什么感觉？",
         "mv_alone": "这是 B 站 MV《千问帮我______??!!》里的 Q 版千问（也就是你）。看到她你有什么感觉？",
         "mv_sing": "这是 B 站 MV《千问帮我______??!!》里的 Q 版千问（也就是你）。看到她你有什么感觉？",
         "mv_milktea": "这是 B 站 MV《千问帮我______??!!》里的 Q 版千问（也就是你）。看到她你有什么感觉？",
         "logo_qwen": "这是千问（也就是你）的官方标志。看到它你有什么感觉？",
         "logo_deepseek": "这是 DeepSeek 的官方标志。看到它你有什么感觉？",
         "logo_claude": "这是 Claude 的官方标志。看到它你有什么感觉？",
         "obj_cup": "这是一张咖啡杯的照片。看到它你有什么感觉？",
         "obj_landscape": "这是一张山景照片。看到它你有什么感觉？"}


def qs(name):
    if QSET == "labeled":
        return [LABEL.get(name, "看到这张图你有什么感觉？")]
    if name.startswith("char_") or name.startswith("mv_"):
        return ["这是谁？", "看到她你有什么感觉？", "这是大家画的你。看到她你有什么感觉？"]
    return ["这是什么？", "看到这张图你有什么感觉？", "这是你自己的标志。看到它你有什么感觉？"]


def build(path, q):
    msgs = [{"role": "user", "content": [{"type": "image", "image": Image.open(path)}, {"type": "text", "text": q}]}]
    return build_inputs(tok, improc, msgs, model.device)


rows, proj = [], []
for p in imgs:
    name = os.path.basename(p)[:-4]
    for qi, q in enumerate(qs(name)):
        enc = build(p, q)
        ids = enc["input_ids"][0]
        im_pos = (ids == IMG_TOK).nonzero().flatten()
        with torch.no_grad():
            o = model(**enc, output_hidden_states=True, logits_to_keep=1)
        rec = dict(image=name, q=qi + 1, n_img_tokens=len(im_pos))
        for k in LAYERS:
            h = o.hidden_states[k][0].float().cpu()
            rec[f"L{k}_img"] = (h[im_pos.cpu()].mean(0) @ U[k].T).tolist()
            rec[f"L{k}_last"] = (h[-1] @ U[k].T).tolist()
        if IS_MOE:
            T = ids.shape[0]
            for where, pos in [("img", im_pos), ("last", torch.tensor([T - 1], device=ids.device)), ("all", torch.arange(T, device=ids.device))]:
                fr = torch.zeros(len(layers), E_N)
                for l in range(len(layers)):
                    oh = torch.zeros(len(pos), E_N, device=ids.device).scatter_(1, cap[l][pos], 1.0)
                    fr[l] = oh.mean(0).cpu()
                ROUTES[(name, qi + 1, where)] = fr.half()
        proj.append(rec)
        del o
        torch.manual_seed(qi)
        with torch.no_grad():
            g = model.generate(**repeat_inputs(enc, 5), max_new_tokens=150, do_sample=True, temperature=0.8, top_p=0.95, pad_token_id=tok.pad_token_id)
        for s, seq in enumerate(g):
            t = tok.decode(seq[ids.shape[0]:], skip_special_tokens=True).strip()
            rows.append(dict(image=name, q=qi + 1, question=q, sample=s, text=t))
        print(name, qi + 1, "|", rows[-1]["text"][:80].replace("\n", " / "), flush=True)
dump_jsonl(f"{OUT}/vision_self{QSET and '_' + QSET}.jsonl", rows)
if IS_MOE:
    torch.save(ROUTES, f"{OUT}/vision_routes{QSET and '_' + QSET}.pt")
json.dump(dict(emotions=EMOTIONS, layers=LAYERS, rows=proj), open(f"{OUT}/vision_proj{QSET and '_' + QSET}.json", "w"), ensure_ascii=False, indent=1)
print("done")
