"""手工版 Qwen2-VL / Qwen3.5 图像预处理（原实验的机器没装 torchvision，transformers 5 的图像处理器都要它；
为了和原实验一致，这里照旧用手写版）。
照 transformers Qwen2VLImageProcessor 的算法：smart_resize 到 32 的倍数（patch 16 × merge 2，像素数夹在
[shortest_edge, longest_edge] 之间）→ 双三次缩放 → /255 → (x-0.5)/0.5 → 复制成 2 帧（temporal_patch_size=2）
→ 切成 (grid_t*grid_h*grid_w, 3*2*16*16) 的 patch 序列。"""
import json, math, os
import numpy as np
import torch
from PIL import Image


class QwenImg:
    def __init__(self, model_dir):
        if os.path.isdir(model_dir):
            cfg = os.path.join(model_dir, "preprocessor_config.json")
        else:  # Hugging Face 仓库名：从缓存里取（没有就下载这一个小文件）
            from huggingface_hub import hf_hub_download
            cfg = hf_hub_download(model_dir, "preprocessor_config.json")
        c = json.load(open(cfg, encoding="utf-8"))
        self.p = c.get("patch_size", 16)
        self.m = c.get("merge_size", 2)
        self.tp = c.get("temporal_patch_size", 2)
        self.mean = np.array(c.get("image_mean", [0.5] * 3), dtype=np.float32)
        self.std = np.array(c.get("image_std", [0.5] * 3), dtype=np.float32)
        s = c.get("size", {})
        self.minp = s.get("shortest_edge", 56 * 56)
        self.maxp = s.get("longest_edge", 28 * 28 * 1280)

    def smart_resize(self, h, w):
        f = self.p * self.m
        hb, wb = max(f, round(h / f) * f), max(f, round(w / f) * f)
        if hb * wb > self.maxp:
            beta = math.sqrt(h * w / self.maxp)
            hb, wb = max(f, math.floor(h / beta / f) * f), max(f, math.floor(w / beta / f) * f)
        elif hb * wb < self.minp:
            beta = math.sqrt(self.minp / (h * w))
            hb, wb = math.ceil(h * beta / f) * f, math.ceil(w * beta / f) * f
        return hb, wb

    def __call__(self, im: Image.Image):
        im = im.convert("RGB")
        h, w = self.smart_resize(im.height, im.width)
        im = im.resize((w, h), Image.BICUBIC)
        x = (np.asarray(im, dtype=np.float32) / 255.0 - self.mean) / self.std  # H W C
        x = x.transpose(2, 0, 1)[None]  # 1 C H W
        x = np.concatenate([x] * self.tp, 0)  # T C H W
        gt, gh, gw = 1, h // self.p, w // self.p
        x = x.reshape(gt, self.tp, 3, gh // self.m, self.m, self.p, gw // self.m, self.m, self.p)
        x = x.transpose(0, 3, 6, 4, 7, 2, 1, 5, 8)
        x = x.reshape(gt * gh * gw, 3 * self.tp * self.p * self.p)
        return torch.from_numpy(np.ascontiguousarray(x)), torch.tensor([[gt, gh, gw]])

    def n_tokens(self, grid):
        return int(grid[0].prod()) // (self.m ** 2)


def build_inputs(tok, improc, msgs_with_images, device):
    """msgs: 对话列表；content 里的 {"type":"image","image":PIL} 会被换成图像占位并展开。"""
    pv, grids, clean = [], [], []
    for m in msgs_with_images:
        if isinstance(m["content"], list):
            cc = []
            for it in m["content"]:
                if it.get("type") == "image":
                    a, g = improc(it["image"]); pv.append(a); grids.append(g)
                    cc.append({"type": "image"})
                else:
                    cc.append(it)
            clean.append({"role": m["role"], "content": cc})
        else:
            clean.append(m)
    text = tok.apply_chat_template(clean, tokenize=False, add_generation_prompt=True, enable_thinking=False)
    parts = text.split("<|image_pad|>")
    assert len(parts) == len(grids) + 1
    text = parts[0] + "".join("<|image_pad|>" * improc.n_tokens(g) + parts[i + 1] for i, g in enumerate(grids))
    enc = dict(tok([text], return_tensors="pt", add_special_tokens=False))
    pad_id = tok.convert_tokens_to_ids("<|image_pad|>")
    enc["mm_token_type_ids"] = (enc["input_ids"] == pad_id).long()
    if pv:
        enc["pixel_values"] = torch.cat(pv)
        enc["image_grid_thw"] = torch.cat(grids)
    return {k: v.to(device) for k, v in enc.items()}


def repeat_inputs(enc, n):
    """把单条多模态输入复制成 n 条（同长，无需 padding），用于一次采样 n 个回答。"""
    out = {}
    for k, v in enc.items():
        if k in ("pixel_values", "image_grid_thw"):
            out[k] = torch.cat([v] * n)
        else:
            out[k] = v.repeat(n, *([1] * (v.dim() - 1)))
    return out
