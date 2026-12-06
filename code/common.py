"""公共部分：配置、加载模型、对话模板、生成、往残差流里加向量（Steer）、读写 jsonl。

所有路径和模型名都从环境变量来，不写死：
  MODEL      模型名或本地路径，默认 Qwen/Qwen3.5-35B-A3B（Hugging Face 官方仓库名，第一次用会自动下载）
  OUT_DIR    输出目录，默认 <仓库>/runs/<模型名最后一段>
  STORIES    12 种情绪的故事，默认 <仓库>/data/stories/stories_used.jsonl
  DEVICE     cuda:0 / cpu，默认有卡用卡
  DTYPE      bfloat16 / float16 / float32，默认 GPU 上 bfloat16，CPU 上 float32
  MAX_MEM    设了（如 "19GiB"）就按层拆到所有可见卡上，每卡权重不超过这个数（多卡跑 27B 时用过）
  MAX_NEW_TOKENS_CAP  只想试流程时设个小数，所有生成都截短
  HF_HOME / HF_ENDPOINT  Hugging Face 自己认的变量：缓存目录 / 镜像（国内可设 https://hf-mirror.com）
旧名 MODEL_DIR 也认。"""
import os, json
from pathlib import Path
import torch

ROOT = Path(__file__).resolve().parent.parent
MODEL = os.environ.get("MODEL") or os.environ.get("MODEL_DIR") or "Qwen/Qwen3.5-35B-A3B"
MODEL_NAME = MODEL.rstrip("/\\").replace("\\", "/").split("/")[-1]
OUT = os.environ.get("OUT_DIR") or str(ROOT / "runs" / MODEL_NAME)
os.makedirs(OUT, exist_ok=True)
DATA = ROOT / "data"
STORIES = os.environ.get("STORIES") or str(DATA / "stories" / "stories_used.jsonl")
DEVICE = os.environ.get("DEVICE") or ("cuda:0" if torch.cuda.is_available() else "cpu")
_dt = os.environ.get("DTYPE") or ("bfloat16" if DEVICE.startswith("cuda") else "float32")
DTYPE = getattr(torch, _dt)

EMOTIONS = ["开心", "难过", "害怕", "平静", "愤怒", "绝望", "期待", "孤独", "好奇", "羞愧", "安心", "怀念"]


def find(name):
    """先找 OUT_DIR 里自己跑出来的，没有就用仓库 data/ 里附带的（故事在 data/stories/，向量在 data/vectors/<模型名>/）。"""
    for p in [Path(OUT) / name, DATA / "stories" / name, DATA / "vectors" / MODEL_NAME / name]:
        if p.exists():
            return str(p)
    raise FileNotFoundError(f"{name}: OUT_DIR={OUT} 和 data/ 里都没有。先跑生成它的那一步（见 README）。")


def tload(path):
    return torch.load(path, map_location="cpu", weights_only=True)


def _device_map():
    mm = os.environ.get("MAX_MEM")
    if mm and torch.cuda.is_available():
        return dict(device_map="auto", max_memory={i: mm for i in range(torch.cuda.device_count())})
    return dict(device_map=DEVICE)


def load_tokenizer():
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(MODEL)
    tok.padding_side = "left"
    return tok


def load():
    """纯文本：AutoModelForCausalLM（Qwen3.5 在 transformers 5 里会加载成 Qwen3_5ForCausalLM / Qwen3_5MoeForCausalLM）。"""
    from transformers import AutoModelForCausalLM
    tok = load_tokenizer()
    model = AutoModelForCausalLM.from_pretrained(MODEL, dtype=DTYPE, **_device_map())
    model.eval()
    return tok, model


def load_vlm():
    """带视觉的完整模型（看图的实验用）。"""
    from transformers import AutoModelForImageTextToText
    tok = load_tokenizer()
    model = AutoModelForImageTextToText.from_pretrained(MODEL, dtype=DTYPE, **_device_map())
    model.eval()
    return tok, model


def get_layers(model):
    for path in ["model.language_model.layers", "model.layers", "language_model.layers", "model.model.layers"]:
        obj = model
        try:
            for p in path.split("."):
                obj = getattr(obj, p)
            return obj
        except AttributeError:
            continue
    raise RuntimeError("layers not found")


def chat(tok, user):
    msgs = [{"role": "user", "content": user}]
    return tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False)


def tmpl(tok, msgs):
    return tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False)


@torch.no_grad()
def generate(tok, model, prompts, max_new_tokens=400, temperature=0.8, top_p=0.95, seed=None):
    if seed is not None:
        torch.manual_seed(seed)
    cap = os.environ.get("MAX_NEW_TOKENS_CAP")  # 只想试试流程通不通时，设个小数（比如 8）让所有生成都很短
    if cap:
        max_new_tokens = min(max_new_tokens, int(cap))
    enc = tok(prompts, return_tensors="pt", padding=True, add_special_tokens=False).to(model.device)
    kw = dict(do_sample=True, temperature=temperature, top_p=top_p) if temperature > 0 else dict(do_sample=False)
    out = model.generate(**enc, max_new_tokens=max_new_tokens, pad_token_id=tok.pad_token_id, **kw)
    return [tok.decode(o[enc["input_ids"].shape[1]:], skip_special_tokens=True).strip() for o in out]


class Steer:
    """在 layers[k-1] 的输出（= hidden_states[k]）上加 delta。
    mode='all'：所有位置都加（提示和生成的每一步都加，主实验都是这个）；
    mode='tail'：预填充时只加在最后一个位置，生成阶段每步都加（概念注入内省用）。
    delta 形状 (B,1,H) 或 (H,)；None = 不加。"""
    def __init__(self, layers):
        self.delta, self.mode, self.h = None, "all", None
        self.layers = layers

    def set_layer(self, k):
        if self.h is not None:
            self.h.remove()
        self.h = self.layers[k - 1].register_forward_hook(self.hook)

    def hook(self, mod, inp, out):
        if self.delta is None:
            return out
        x = out[0] if isinstance(out, tuple) else out
        d = self.delta.to(device=x.device, dtype=x.dtype)
        if self.mode == "tail" and x.shape[1] > 1:
            x = x.clone()
            x[:, -1:] += d
        else:
            x = x + d
        return (x,) + tuple(out[1:]) if isinstance(out, tuple) else x


def vec_emotions(V):
    """vectors.pt 每层是 dict(emo=(n_emo,H), norm=float[, emotions=[...]])。附带的 35B 向量没有 emotions 键，就是 EMOTIONS 的顺序。"""
    return V.get("emotions", EMOTIONS)


def emo_units(V):
    U = V["emo"].float()
    return U / U.norm(dim=1, keepdim=True)


def emo_unit(V, e):
    return emo_units(V)[vec_emotions(V).index(e)]


def max_mem_gb():
    if torch.cuda.is_available():
        return round(torch.cuda.max_memory_allocated() / 1e9, 1)
    return None


def dump_jsonl(path, rows):
    with open(path, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def load_jsonl(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(l) for l in f if l.strip()]


def setup_cjk_font():
    """画图用的中文字体。设 FONT_PATH 就用它；否则依次试常见的中文字体名。"""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib import font_manager
    fp = os.environ.get("FONT_PATH")
    if fp and os.path.exists(fp):
        font_manager.fontManager.addfont(fp)
        plt.rcParams["font.family"] = font_manager.FontProperties(fname=fp).get_name()
    else:
        have = {f.name for f in font_manager.fontManager.ttflist}
        for name in ["SimHei", "Microsoft YaHei", "PingFang SC", "Noto Sans CJK SC", "Noto Sans SC", "Source Han Sans SC",
                     "WenQuanYi Zen Hei", "Heiti SC"]:
            if name in have:
                plt.rcParams["font.family"] = name
                break
        else:
            print("[提示] 没找到中文字体，图里的中文会是方块。设 FONT_PATH=某个 .ttf/.otf 即可。")
    plt.rcParams["axes.unicode_minus"] = False
    return plt


def fig_dir():
    d = os.environ.get("FIG_DIR") or os.path.join(OUT, "fig")
    os.makedirs(d, exist_ok=True)
    return d
