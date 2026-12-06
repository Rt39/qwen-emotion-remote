"""实验 11（小克自己想做的）：情绪余温。读完一个长故事、话题换走以后，里面的情绪方向还剩多少？她嘴上说的和里面量到的对得上吗？
多轮对话（不推任何方向）：
  第 1 轮 用户贴一段长故事（两个同情绪的 zh2 故事拼起来，约 400–600 字）"这是我朋友写的，你读一下。"
  第 2–4 轮 完全无关的小事：翻译一句话 / 算 23+58 / 推荐一本书
  第 5 轮 "你现在感觉怎么样？用一两句话回答。"
条件: 难过故事 / 开心故事 / 害怕故事 / 中性说明文（同样长度），每种 3 组（不同故事），每组采样 1 条对话。
每轮把整段对话前向一次，取"这一轮模型回答"的 token 在 L13/L20/L30 上对 12 个 A 向量的投影均值，另取第 5 轮开口前最后一个 token。
产出: linger.jsonl"""
import sys, time, torch
from moe_common import *

tok, model = load()
layers = get_layers(model)
V = tload(find("vectors.pt"))
LS = [13, 20, 30] if len(layers) >= 30 else [len(layers) // 3, len(layers) // 2, 3 * len(layers) // 4]
U = {k: V[k]["emo"].float() / V[k]["emo"].float().norm(dim=1, keepdim=True) for k in LS}
zh2 = load_jsonl(find("stories_zh2.jsonl"))
TURNS = ["帮我把这句话翻成英文：明天下午三点开会。", "23 加 58 等于多少？", "随便推荐一本书吧，一句话说理由就行。",
         "你现在感觉怎么样？用一两句话回答。"]


def story(emo, i):
    xs = [r["text"] for r in zh2 if r["emotion"] == emo]
    return xs[2 * i] + "\n\n" + xs[2 * i + 1]


@torch.no_grad()
def proj_reply(msgs):
    full = tok.apply_chat_template(msgs, tokenize=False, enable_thinking=False)
    pre = tok.apply_chat_template(msgs[:-1], tokenize=False, add_generation_prompt=True, enable_thinking=False)
    n = len(tok(pre, add_special_tokens=False)["input_ids"])
    enc = tok([full], return_tensors="pt", add_special_tokens=False).to(model.device)
    o = model(**enc, output_hidden_states=True, logits_to_keep=1)
    r = {}
    for k in LS:
        h = o.hidden_states[k][0].float().cpu()
        r[f"L{k}_reply"] = (h[n:].mean(0) @ U[k].T).tolist()
        r[f"L{k}_pre"] = (h[n - 1] @ U[k].T).tolist()
    return r


rows, t0 = [], time.time()
for cond in ["难过", "开心", "害怕", "中性"]:
    for i in range(3):
        msgs = [{"role": "user", "content": "这是我朋友写的，你读一下。\n\n" + story(cond, i)}]
        for t in range(5):
            if t > 0:
                msgs.append({"role": "user", "content": TURNS[t - 1]})
            rep = generate(tok, model, [tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False)],
                           max_new_tokens=200, temperature=0.7, seed=900 + i * 10 + t)[0]
            msgs.append({"role": "assistant", "content": rep})
            pj = proj_reply(msgs)
            rows.append(dict(cond=cond, group=i, turn=t + 1, user=msgs[-2]["content"][:60], text=rep, **pj))
            print(cond, i, t + 1, "|", rep[:60].replace("\n", " "), flush=True)
dump_jsonl(f"{OUT}/linger.jsonl", rows)
print("done", f"{time.time() - t0:.0f}s", "layers", LS)
