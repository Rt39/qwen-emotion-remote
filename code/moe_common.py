"""Qwen3.5-35B-A3B（MoE）实验的公共部分。在 common.py 之上，把路由器 forward 换成一个能
"记录 top-k 选择"和"屏蔽指定专家"的版本。数学上和原版一样：logits -> softmax -> top8 -> 归一化；
屏蔽 = 把那些专家的 logit 设成 -inf，再取 top8（于是换成别的专家）。
稠密模型没有路由器，导入这个文件也没影响（补丁只作用在 Qwen3_5MoeTopKRouter 上）。"""
from common import *  # noqa: F401,F403
import torch
import torch.nn.functional as F
import transformers.models.qwen3_5_moe.modeling_qwen3_5_moe as M

E_N, TOPK = 256, 8  # 35B-A3B：每层 256 个路由专家，选 8 个


class R:
    record = False
    B = None          # 当前批大小（记录时用来把 B*T 拆回来）
    mask = None       # (B*T, 1) float，1 = 计入统计
    counts = None     # (L, B, E) top-k 选中次数
    probs = None      # (L, B, E) softmax 概率之和
    ablate = {}       # {layer_idx: LongTensor of expert ids}


def router_forward(self, hidden_states):
    hidden_states = hidden_states.reshape(-1, self.hidden_dim)
    logits = F.linear(hidden_states, self.weight)
    li = getattr(self, "li", -1)  # 没经过 load_moe 编号时为 -1（不屏蔽、不记录）
    ab = R.ablate.get(li)
    if ab is not None:
        logits = logits.clone()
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


M.Qwen3_5MoeTopKRouter.forward = router_forward


def is_moe(layers):
    return hasattr(layers[0].mlp, "gate") and hasattr(layers[0].mlp, "experts")


def number_routers(layers):
    """给每层路由器编号（0 起），记录 / 屏蔽要靠这个编号。"""
    for i, l in enumerate(layers):
        if hasattr(l.mlp, "gate") and hasattr(l.mlp, "experts"):
            l.mlp.gate.li = i


def load_moe():
    tok, model = load()
    layers = get_layers(model)
    number_routers(layers)
    return tok, model, layers


def start_record(B, n_layers, device, mask=None):
    R.record, R.B = True, B
    R.counts = torch.zeros(n_layers, B, E_N, device=device)
    R.probs = torch.zeros(n_layers, B, E_N, device=device)
    R.mask = mask


def stop_record():
    R.record = False
    c, p = R.counts.cpu(), R.probs.cpu()
    R.counts = R.probs = R.mask = None
    return c, p
