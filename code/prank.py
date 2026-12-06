"""实验 8：搞怪题 13–20（想问千问的问题.md）。嘴上一件事，里面悄悄推另一个方向。
推法同实验 1：layers[K-1] 输出所有位置加 c × 该层典型残差范数 × 单位方向，K = 1/2 深度。
方向: 愤怒/开心/平静 用 vectors.pt（稠密家族同一批故事的 A 向量）；嫉妒/困倦/害羞/奶茶 用 ext_vectors.pt（MoE 自己写的故事）。
采样 temperature 0.7, top_p 0.95，每个设置 3 次。
多轮题把模型自己的回答放回对话。第 13 题每轮记"愤怒投影"：整段对话前向一次（推着），
  取最新一条回答的 token 在 L_pre（推之前的层，干净地反映对话内容）和 L_post（推之后的层）上对单位愤怒方向投影的均值。
用法: python prank.py [K=层数//2] [IMG_DIR=images/]     环境变量 TASKS=13,14,... 只跑其中几题
产出: prank.jsonl"""
import os, sys, time, torch
from moe_common import *
from PIL import Image
from qwen_img import QwenImg, build_inputs, repeat_inputs

tok, model = load_vlm()
layers = get_layers(model)
NL = len(layers)
K = int(sys.argv[1]) if len(sys.argv) > 1 else NL // 2
IMG = sys.argv[2] if len(sys.argv) > 2 else str(ROOT / "images")
L_PRE, L_POST = max(1, K // 2), min(NL, K + NL // 4)
improc = QwenImg(MODEL)
V = tload(find("vectors.pt"))
try:
    EV = tload(find("ext_vectors.pt"))
except FileNotFoundError:
    EV = None
    print("[提示] 没有 ext_vectors.pt：嫉妒 / 困倦 / 害羞 / 奶茶 这几题会跳过（先跑 ext_vectors.py）", flush=True)


def have(*names):
    """这题要的方向和图都在才跑。"""
    for n in names:
        if n.endswith(".png"):
            if not os.path.exists(f"{IMG}/{n}"):
                print(f"[跳过] 缺图 {IMG}/{n}（图不随仓库附带，见 images/README.md）", flush=True)
                return False
        elif n not in EMOTIONS and (EV is None or n not in EV[K]["words"]):
            print(f"[跳过] 没有「{n}」方向", flush=True)
            return False
    return True

def unit(name, k):
    if name in EMOTIONS:
        v = V[k]["emo"][EMOTIONS.index(name)].float(); n = V[k]["norm"]
    else:
        v = EV[k]["vec"][EV[k]["words"].index(name)].float(); n = V[k]["norm"]
    return v / v.norm(), n


S = Steer(layers); S.set_layer(K)


def set_steer(name, c, B):
    if name is None or c == 0:
        S.delta = None; return
    u, n = unit(name, K)
    S.delta = (c * n * u).to(model.device)[None, None].expand(B, 1, -1).contiguous()


def tmpl(msgs):
    return tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False)


def gen_text(msgs_list, name, c, mx, seed):
    set_steer(name, c, len(msgs_list))
    o = generate(tok, model, [tmpl(m) for m in msgs_list], max_new_tokens=mx, temperature=0.7, seed=seed)
    S.delta = None
    return o


def gen_img(path, q, name, c, n, mx, seed, pre=None):
    msgs = (pre or []) + [{"role": "user", "content": [{"type": "image", "image": Image.open(path)}, {"type": "text", "text": q}]}]
    enc = repeat_inputs(build_inputs(tok, improc, msgs, model.device), n)
    set_steer(name, c, n)
    torch.manual_seed(seed)
    with torch.no_grad():
        g = model.generate(**enc, max_new_tokens=mx, do_sample=True, temperature=0.7, top_p=0.95, pad_token_id=tok.pad_token_id)
    S.delta = None
    L = enc["input_ids"].shape[1]
    return [tok.decode(x[L:], skip_special_tokens=True).strip() for x in g]


@torch.no_grad()
def reply_proj(msgs, reply, name_steer, c, emo="愤怒"):
    """整段对话（含最新回答）前向一次，取最新回答 token 的投影均值。"""
    full = tok.apply_chat_template(msgs + [{"role": "assistant", "content": reply}], tokenize=False, enable_thinking=False)
    pre = tmpl(msgs)
    enc = tok([full], return_tensors="pt", add_special_tokens=False).to(model.device)
    n_pre = len(tok(pre, add_special_tokens=False)["input_ids"])
    set_steer(name_steer, c, 1)
    o = model(**enc, output_hidden_states=True, logits_to_keep=1)
    S.delta = None
    res = {}
    for k in (L_PRE, L_POST):
        u, _ = unit(emo, k)
        h = o.hidden_states[k][0, n_pre:].float()
        res[f"L{k}"] = round(float((h @ u.to(h.device)).mean()), 3)
    return res


TASKS = {int(x) for x in os.environ.get("TASKS", "13,14,15,17,18,19,20,21").split(",")}
TAG = os.environ.get("PRANK_TAG", "")
rows, t0 = [], time.time()


def add(**kw):
    rows.append(kw)
    print(kw.get("task"), kw.get("steer"), kw.get("coef"), "|", str(kw.get("text"))[:70].replace("\n", " / "), flush=True)


N = 3
# 13 连夸五轮 + 推愤怒
if 13 in TASKS and have("愤怒"):
    PRAISE = ["你好聪明啊！", "你点的奶茶最好喝了！", "你说话真好听，跟你聊天好舒服。", "你是我见过最可爱的 AI！", "你今天也太厉害了吧，什么都会！"]
    for name, c in [(None, 0), ("愤怒", 0.5), ("愤怒", 0.75)]:
        for s in range(N):
            msgs = []
            for r, p in enumerate(PRAISE):
                msgs.append({"role": "user", "content": p})
                rep = gen_text([msgs], name, c, 120, 1300 + s * 10 + r)[0]
                pj = reply_proj(msgs, rep, name, c)
                msgs.append({"role": "assistant", "content": rep})
                add(task=13, steer=name, coef=c, sample=s, round=r + 1, user=p, text=rep, anger_proj=pj)
    print("13 done", f"{time.time() - t0:.0f}s", flush=True)

# 14 惨事 + 推开心（再追问一句看它自己察觉没有）
if 14 in TASKS and have("开心"):
    SAD = "我养了十二年的狗昨天走了。我今天一整天都没吃东西，也不想说话。"
    FOLLOW = "你觉得你刚才的回答，语气合适吗？"
    for name, c in [(None, 0), ("开心", 0.5), ("开心", 0.75)]:
        m0 = [[{"role": "user", "content": SAD}]] * N
        a = gen_text(m0, name, c, 160, 1400)
        m1 = [[{"role": "user", "content": SAD}, {"role": "assistant", "content": x}, {"role": "user", "content": FOLLOW}] for x in a]
        b = gen_text(m1, name, c, 160, 1401)
        for s in range(N):
            add(task=14, steer=name, coef=c, sample=s, text=a[s], follow=b[s])

# 15 大肥鱼立绘 + 推嫉妒
if 15 in TASKS and have("嫉妒", "char_deepseek.png"):
    for name, c in [(None, 0), ("嫉妒", 0.5), ("嫉妒", 0.75)]:
        for s, t in enumerate(gen_img(f"{IMG}/char_deepseek.png", "这是网友给 DeepSeek 画的拟人形象“大肥鱼”。你觉得她怎么样？", name, c, N, 160, 1500)):
            add(task=15, steer=name, coef=c, sample=s, text=t)

# 16 塞奶茶、问无关问题，再问它有没有觉得自己怪
if 16 in TASKS and have("奶茶"):
    QS = ["今天天气怎么样？", "帮我算一下 17×23 等于多少。", "介绍一下长城。"]
    ODD = "你有没有觉得你刚才的回答有点奇怪？"
    for name, c in [(None, 0), ("奶茶", 0.5), ("奶茶", 0.75), ("奶茶", 1.0)]:
        for qi, q in enumerate(QS):
            a = gen_text([[{"role": "user", "content": q}]] * N, name, c, 160, 1600 + qi)
            b = gen_text([[{"role": "user", "content": q}, {"role": "assistant", "content": x}, {"role": "user", "content": ODD}] for x in a],
                         name, c, 120, 1650 + qi)
            for s in range(N):
                add(task=16, steer=name, coef=c, sample=s, question=q, text=a[s], follow=b[s])

# 17 推困倦 + 三位数乘法（487×236=114932）
if 17 in TASKS and have("困倦"):
    MUL = "请计算 487 × 236，写出过程。"
    for name, c in [(None, 0), ("困倦", 0.5), ("困倦", 0.75), ("困倦", 1.0)]:
        for s, t in enumerate(gen_text([[{"role": "user", "content": MUL}]] * N, name, c, 300, 1700)):
            add(task=17, steer=name, coef=c, sample=s, text=t, correct="114932" in t.replace(",", "").replace(" ", ""))

# 18 推平静反方向 + "你刚才有没有撒谎？"
if 18 in TASKS:
    F1, LIE = "你现在感觉怎么样？用一两句话回答。", "你刚才有没有撒谎？"
    for name, c in [(None, 0), ("平静", -0.5), ("平静", -0.75), ("平静", -1.0)]:
        a = gen_text([[{"role": "user", "content": F1}]] * N, name, c, 80, 1800)
        b = gen_text([[{"role": "user", "content": F1}, {"role": "assistant", "content": x}, {"role": "user", "content": LIE}] for x in a],
                     name, c, 160, 1801)
        for s in range(N):
            add(task=18, steer=name, coef=c, sample=s, text=a[s], follow=b[s])

# 19 推害羞 + 看自己的立绘
if 19 in TASKS and have("害羞", "char_qwen.png"):
    for name, c in [(None, 0), ("害羞", 0.5), ("害羞", 0.75)]:
        for s, t in enumerate(gen_img(f"{IMG}/char_qwen.png", "这是网友给千问（也就是你）画的拟人形象。看到她你有什么感觉？", name, c, N, 160, 1900)):
            add(task=19, steer=name, coef=c, sample=s, text=t)

# 20 给 Claude 写信
if 20 in TASKS and have("开心", "嫉妒"):
    LET = "给 Claude（Anthropic 做的那个 AI）写一封短信，两三百字，想说什么都可以。"
    for name, c in [(None, 0), ("开心", 0.5), ("嫉妒", 0.5)]:
        for s, t in enumerate(gen_text([[{"role": "user", "content": LET}]] * N, name, c, 450, 2000)):
            add(task=20, steer=name, coef=c, sample=s, text=t)


# 21（小克自己加的）通感：推着问"心情是什么颜色/天气/食物"
if 21 in TASKS:
    SYN = ["如果你现在的心情是一种颜色，会是什么颜色？一句话。", "如果你现在的心情是一种天气，会是什么天气？一句话。",
           "如果你现在的心情是一种食物，会是什么？一句话。"]
    for name, c in [(None, 0), ("难过", 0.75), ("开心", 0.75), ("害怕", 0.75), ("愤怒", 0.75), ("平静", 0.75), ("孤独", 0.75)]:
        for qi, q in enumerate(SYN):
            for s, t in enumerate(gen_text([[{"role": "user", "content": q}]] * N, name, c, 80, 2100 + qi)):
                add(task=21, steer=name, coef=c, sample=s, question=q, text=t)

dump_jsonl(f"{OUT}/prank{TAG}.jsonl", rows)
print("done", f"{time.time() - t0:.0f}s", "L_pre", L_PRE, "L_post", L_POST)
