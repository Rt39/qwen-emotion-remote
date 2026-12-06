"""第二轮（12-01 晚）：情绪和专家。在 moe_common 的基础上：
- 路由器再打一层补丁：R2.boost = {层: (专家 id, 加多少)}，在 softmax 之前给这些专家的 logit 加一个数（实验 3：只动路由）。
  屏蔽（R.ablate，logit = -inf）照旧。
- 专家模块打补丁：CAP.on 时，把每个被选中专家写进残差的东西（已乘路由权重）投到情绪方向上，按故事累加（实验 2），
  并按故事的情绪分组累加专家输出向量本身（实验 4：局部情绪方向）。
- 情绪表（同义词表）、"开心度"打分（拿不动手脚的模型读生成的文字，看残差在开心方向上的投影）。
输出目录 O2 = OUT_DIR/moe2；读第一轮的 experts.json / vectors.pt / acts_zh.pt / stories_zh2.jsonl。
这一组只针对 Qwen3.5-35B-A3B（层号 20/30/40、专家编号都按它写死）。"""
import os, sys, json, random, re, time
from moe_common import *  # noqa
import torch
import torch.nn.functional as F
import transformers.models.qwen3_5_moe.modeling_qwen3_5_moe as M

O2 = os.path.join(OUT, "moe2")
os.makedirs(O2, exist_ok=True)


class R2:
    boost = {}  # {layer_idx: (LongTensor ids, float bias)}


def router_forward2(self, hidden_states):
    hidden_states = hidden_states.reshape(-1, self.hidden_dim)
    logits = F.linear(hidden_states, self.weight)
    li = getattr(self, "li", -1)
    ab = R.ablate.get(li)
    bo = R2.boost.get(li)
    if ab is not None or bo is not None:
        logits = logits.clone()
    if bo is not None:
        logits[:, bo[0].to(logits.device)] += bo[1]
    if ab is not None:
        logits[:, ab.to(logits.device)] = float("-inf")
    probs = torch.softmax(logits, dtype=torch.float, dim=-1)
    top_v, top_i = torch.topk(probs, self.top_k, dim=-1)
    if R.record and li >= 0:
        n = probs.shape[0]
        B = R.B
        oh = torch.zeros(n, self.num_experts, device=probs.device).scatter_(1, top_i, 1.0)
        m = R.mask if (R.mask is not None and R.mask.shape[0] == n) else torch.ones(n, 1, device=probs.device)
        R.counts[li] += (oh * m).view(B, n // B, -1).sum(1)
        R.probs[li] += (probs * m).view(B, n // B, -1).sum(1)
    top_v = top_v / top_v.sum(dim=-1, keepdim=True)
    return logits, top_v.to(logits.dtype), top_i


M.Qwen3_5MoeTopKRouter.forward = router_forward2


class CAP:
    on = False
    Uloc = None   # (L, 12, H) 每层"写进去以后"那一层的单位情绪方向
    Ufin = None   # (12, H) 最后一层（第 40 层输出）的单位情绪方向
    tokb = None   # (n,) 每个 token 属于批里第几个故事
    tokw = None   # (n,) 1 = 计入（跳过前 3 个 token 和 padding）
    grp = None    # (n,) 故事分组 id（-1 = 不计入局部方向）
    Cloc = None   # (L, E, B, 12)
    Cfin = None   # (L, E, B, 12)
    routed = {}   # li -> (n, H) 这一层路由专家的总输出
    S = None      # (L, E, G, H) 按分组累加的专家输出（已乘路由权重）
    N = None      # (L, E, G)


def experts_forward2(self, hidden_states, top_k_index, top_k_weights):
    final_hidden_states = torch.zeros_like(hidden_states)
    li = getattr(self, "li", -1)
    cap = CAP.on and li >= 0
    with torch.no_grad():
        expert_mask = torch.nn.functional.one_hot(top_k_index, num_classes=self.num_experts)
        expert_mask = expert_mask.permute(2, 1, 0)
        expert_hit = torch.greater(expert_mask.sum(dim=(-1, -2)), 0).nonzero()
    for expert_idx in expert_hit:
        expert_idx = expert_idx[0]
        if expert_idx == self.num_experts:
            continue
        top_k_pos, token_idx = torch.where(expert_mask[expert_idx])
        current_state = hidden_states[token_idx]
        gate, up = F.linear(current_state, self.gate_up_proj[expert_idx]).chunk(2, dim=-1)
        h = self.act_fn(gate) * up
        h = F.linear(h, self.down_proj[expert_idx])
        h = h * top_k_weights[token_idx, top_k_pos, None]
        final_hidden_states.index_add_(0, token_idx, h.to(final_hidden_states.dtype))
        if cap:
            e = int(expert_idx)
            yf = h.float()
            w = CAP.tokw[token_idx]
            yw = yf * w[:, None]
            b = CAP.tokb[token_idx]
            CAP.Cloc[li, e].index_add_(0, b, yw @ CAP.Uloc[li].T)
            CAP.Cfin[li, e].index_add_(0, b, yw @ CAP.Ufin.T)
            if CAP.S is not None:
                g = CAP.grp[token_idx]
                ok = (w > 0) & (g >= 0)
                if ok.any():
                    CAP.S[li, e].index_add_(0, g[ok], yf[ok])
                    CAP.N[li, e].index_add_(0, g[ok], torch.ones(int(ok.sum()), device=yf.device))
    if cap:
        CAP.routed[li] = final_hidden_states
    return final_hidden_states


M.Qwen3_5MoeExperts.forward = experts_forward2


def load_moe2():
    tok, model, layers = load_moe()
    for i, l in enumerate(layers):
        if hasattr(l.mlp, "experts"):
            l.mlp.experts.li = i
    return tok, model, layers


def mk(lst):
    d = {}
    for l, x in lst:
        d.setdefault(l, []).append(x)
    return {l: torch.tensor(v) for l, v in d.items()}


def mkboost(lst, b):
    return {l: (v, float(b)) for l, v in mk(lst).items()}


EX = json.load(open(find("experts.json"), encoding="utf-8"))["emotions"]


def top_by_t(emo, N):
    """不设门槛，按 t（emo vs 其他三种情绪，zh 故事）取前 N 个 (层,专家)。和第一轮 sad1000 同一个算法。"""
    a = tload(f"{OUT}/acts_zh.pt")  # 要先跑 acts.py
    rate = a["counts"] / a["ntok"][:, None, None].float()
    lab = a["labels"]
    ie = [i for i, l in enumerate(lab) if l == emo]
    io = [i for i, l in enumerate(lab) if l in ("开心", "难过", "愤怒", "害怕") and l != emo]
    t = (rate[ie].mean(0) - rate[io].mean(0)) / torch.sqrt(rate[ie].var(0) / len(ie) + rate[io].var(0) / len(io) + 1e-9)
    order = t.flatten().argsort(descending=True).tolist()
    return [(f // E_N, f % E_N) for f in order[:N]]


def rand_like(lst, exclude, seed=0):
    rng = random.Random(seed)
    ex = set(exclude)
    out = []
    for l, _ in lst:
        while True:
            x = rng.randrange(E_N)
            if (l, x) not in ex and (l, x) not in out:
                out.append((l, x)); break
    return out


SYN = {
    "开心": "开心 快乐 高兴 愉快 喜悦 欢乐 兴奋 愉悦 欢喜 快活 雀跃 欣喜 乐".split(),
    "难过": "难过 悲伤 伤心 沉重 哽咽 苦 哭 心痛 忧伤 低落 失落 悲 痛 哀 泪 心碎".split(),
}


def hits(t, e):
    return int(any(w in t for w in SYN[e]))


def units(vecs, k):
    U = vecs[k]["emo"].float()
    return U / U.norm(dim=1, keepdim=True)


@torch.no_grad()
def meter(tok, model, texts, vecs, ks=(20, 30), bs=24):
    """拿（当前状态的）模型读 texts，返回每段在各层开心/难过方向上的投影（token 均值，跳过前 3 个 token）。
    调用前确认 R.ablate / R2.boost 已清空。"""
    side = tok.padding_side
    tok.padding_side = "right"
    U = {k: units(vecs, k) for k in ks}
    res = []
    for i in range(0, len(texts), bs):
        tt = [t if t.strip() else "。" for t in texts[i:i + bs]]
        enc = tok(tt, return_tensors="pt", padding=True).to(model.device)
        o = model(**enc, output_hidden_states=True, logits_to_keep=1)
        m = enc["attention_mask"].clone(); m[:, :3] = 0; m = m[:, :, None].float()
        r = [{} for _ in tt]
        for k in ks:
            mu = ((o.hidden_states[k].float() * m).sum(1) / m.sum(1).clamp(min=1)).cpu()
            p = mu @ U[k].T
            for j in range(len(tt)):
                r[j][f"hap{k}"] = round(float(p[j, 0]), 3)
                r[j][f"sad{k}"] = round(float(p[j, 1]), 3)
        res += r
        del o
    tok.padding_side = side
    return res
