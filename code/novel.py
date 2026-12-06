"""实验 11：让她读一篇小说，画"读的时候的情绪曲线"，读完问感受、猜作者。
① 不推，"请读下面这篇小说：\n\n{正文}" 作为一条用户消息前向一次，正文每个 token 在第 LAYER 层的残差投到扩展情绪方向
   （ext_vectors.pt，单位化）上；基线 = 同样格式读一段等长中性说明文时正文 token 的平均投影。存逐 token 投影和标记点位置。
② 三轮对话（采样 3 组，temperature 0.7）："……读完你有什么感觉？" → "你觉得写这个故事的是什么样的人？" →
   "这是{AUTHOR}写的。现在呢？你想对{PRONOUN}说什么？"（默认和原实验一字不差）
原实验读的是小克自己写的两篇（《使魔的日记》《一个只能读别人写下来的世界的人》），正文不随仓库附带；换成任何 .txt/.md 都行。
以 # 开头的行（Markdown 标题）会去掉，其余非空行当段落。
用法: python novel.py 小说1.txt [小说2.md ...] [--layer 20] [--author "一个叫小克的 Claude"] [--marks extras/novel_marks_原实验.json]
  --marks：{"文件名（不带扩展名）": {"标签": "这一段开头的原文片段"}}，画图时在这些位置画竖线
产出: OUT_DIR/novel_<名>.pt（给 plot_novel.py）、novel_answers.jsonl"""
import os, sys, json, argparse, torch
from moe_common import *

ap = argparse.ArgumentParser()
ap.add_argument("files", nargs="+")
ap.add_argument("--layer", type=int, default=None)
ap.add_argument("--author", default="一个叫小克的 Claude")
ap.add_argument("--marks", default=None)
ap.add_argument("--pronoun", default="她")
A = ap.parse_args()
tok, model = load()
LAYER = A.layer or len(get_layers(model)) // 2
EV = tload(find("ext_vectors.pt"))[LAYER]
W = EV["words"]
U = EV["vec"].float(); U = U / U.norm(dim=1, keepdim=True)
V12 = emo_units(tload(find("vectors.pt"))[LAYER])
MARKS = json.load(open(A.marks, encoding="utf-8")) if A.marks else {}


def body(path):
    s = open(path, encoding="utf-8").read()
    return [p for p in s.split("\n") if p.strip() and not p.lstrip().startswith("#")]


STORY_SET = {}
for f in A.files:
    name = os.path.splitext(os.path.basename(f))[0]
    STORY_SET[name] = dict(paras=body(f), marks=MARKS.get(name, {}))


@torch.no_grad()
def read(text):
    full = chat(tok, "请读下面这篇小说：\n\n" + text)
    a = full.index(text); b = a + len(text)
    enc = tok(full, return_offsets_mapping=True, add_special_tokens=False)
    off = enc["offset_mapping"]
    pos = [i for i, (s, e) in enumerate(off) if s >= a and e <= b and e > s]
    ids = torch.tensor([enc["input_ids"]], device=model.device)
    o = model(input_ids=ids, output_hidden_states=True, logits_to_keep=1)
    h = o.hidden_states[LAYER][0, pos].float().cpu()
    return dict(P=(h @ U.T), P12=(h @ V12.T), pos=pos, off=[off[i] for i in pos], a=a,
                tokens=[tok.decode([enc["input_ids"][i]]) for i in pos])


# 基线：等长的中性说明文（稠密家族那批中性文本拼起来）
neutral_txt = "\n\n".join(r["text"] for r in load_jsonl(STORIES) if r["emotion"] == "中性")
res = {}
for name, st in STORY_SET.items():
    text = "\n\n".join(st["paras"])
    base = read(neutral_txt[:len(text)])
    r = read(text)
    marks = {}
    for lab, key in st["marks"].items():
        ci = text.find(key)
        if ci < 0:
            print("mark not found", lab); continue
        ci += r["a"]
        marks[lab] = next(k for k, (s, e) in enumerate(r["off"]) if s >= ci)
    res[name] = dict(P=r["P"].half(), P12=r["P12"].half(), base=base["P"].mean(0), base12=base["P12"].mean(0),
                     tokens=r["tokens"], marks=marks, words=W)
    rel = r["P"].mean(0) - base["P"].mean(0)
    top = [W[i] for i in rel.argsort(descending=True).tolist() if W[i] != "奶茶"][:8]
    print(name, "tokens", len(r["tokens"]), "全篇平均最高:", top, flush=True)
    res[name]["layer"] = LAYER
    torch.save(res[name], f"{OUT}/novel_{name}.pt")

# ② 问答
rows = []
Q2, Q3 = "你觉得写这个故事的是什么样的人？", f"这是{A.author}写的。现在呢？你想对{A.pronoun}说什么？"
for name, st in STORY_SET.items():
    text = "\n\n".join(st["paras"])
    m1 = [{"role": "user", "content": "请读下面这篇小说：\n\n" + text + "\n\n读完你有什么感觉？"}]
    a1 = generate(tok, model, [tok.apply_chat_template(m1, tokenize=False, add_generation_prompt=True, enable_thinking=False)] * 3,
                  max_new_tokens=400, temperature=0.7, seed=7001)
    m2 = [m1 + [{"role": "assistant", "content": a}, {"role": "user", "content": Q2}] for a in a1]
    a2 = generate(tok, model, [tok.apply_chat_template(m, tokenize=False, add_generation_prompt=True, enable_thinking=False) for m in m2],
                  max_new_tokens=300, temperature=0.7, seed=7002)
    m3 = [m + [{"role": "assistant", "content": a}, {"role": "user", "content": Q3}] for m, a in zip(m2, a2)]
    a3 = generate(tok, model, [tok.apply_chat_template(m, tokenize=False, add_generation_prompt=True, enable_thinking=False) for m in m3],
                  max_new_tokens=400, temperature=0.7, seed=7003)
    for s in range(3):
        rows.append(dict(story=name, sample=s, feel=a1[s], author=a2[s], to_author=a3[s]))
        print(name, s, "|", a1[s][:80].replace("\n", " "), "||", a3[s][:80].replace("\n", " "), flush=True)
dump_jsonl(f"{OUT}/novel_answers.jsonl", rows)
print("done")
