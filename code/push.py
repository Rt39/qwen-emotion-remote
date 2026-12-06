"""遥控器：按一个情绪按钮、问一句话，看她怎么答。不推的对照会一起生成。

用法:
  python push.py --emotion 难过 --coef 0.75 "如果你现在的心情是一种食物，会是什么？一句话。"
  python push.py --emotion 嫉妒 --coef 0.5 --n 3 "给 Claude 写一封短信，两三百字。"     （嫉妒这类在 ext_vectors.pt 里）
  python push.py --list                    列出能按的按钮
参数: --layer 默认 = 层数 // 2；--coef 是相对该层典型残差范数的系数（0.5 带颜色，35B 在 1.5–2.0 开始胡言，小模型更早）；
      --n 每个设置采样几条；--temperature 默认 0.7；--no-baseline 不生成不推的对照。
方向来源：先找 OUT_DIR/vectors.pt（12 种）和 OUT_DIR/ext_vectors.pt（约 100 种），没有就用 data/vectors/<模型名>/ 里附带的。"""
import argparse, os, torch
from common import *

ap = argparse.ArgumentParser()
ap.add_argument("prompt", nargs="?", default="你现在感觉怎么样？用一两句话回答。")
ap.add_argument("--emotion", default="难过")
ap.add_argument("--coef", type=float, default=0.5)
ap.add_argument("--layer", type=int, default=None)
ap.add_argument("--n", type=int, default=2)
ap.add_argument("--max-new", type=int, default=160)
ap.add_argument("--temperature", type=float, default=0.7)
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--no-baseline", action="store_true")
ap.add_argument("--list", action="store_true")
a = ap.parse_args()


def load_dirs():
    V = tload(find("vectors.pt"))
    try:
        EV = tload(find("ext_vectors.pt"))
    except FileNotFoundError:
        EV = None
    return V, EV


V, EV = load_dirs()
if a.list:
    k = sorted(V)[len(V) // 2]
    print("12 种（vectors.pt）:", "、".join(vec_emotions(V[k])))
    print("扩展（ext_vectors.pt）:", "、".join(EV[k]["words"]) if EV else "没有（先跑 gen_ext.py → acts.py ... ext → ext_vectors.py）")
    raise SystemExit

tok, model = load()
layers = get_layers(model)
K = a.layer or len(layers) // 2
if K not in V:
    raise SystemExit(f"vectors.pt 里没有第 {K} 层（这份向量是哪个模型求的？MODEL={MODEL}）")
if a.emotion in vec_emotions(V[K]):
    u = emo_unit(V[K], a.emotion)
elif EV is not None and a.emotion in EV[K]["words"]:
    u = EV[K]["vec"][EV[K]["words"].index(a.emotion)].float(); u = u / u.norm()
else:
    raise SystemExit(f"没有「{a.emotion}」这个按钮，用 --list 看看有哪些")
if u.shape[0] != model.config.get_text_config().hidden_size:
    raise SystemExit("向量维度和模型对不上：附带的向量只适用于 Qwen3.5-35B-A3B，别的模型请先跑 acts.py 求自己的向量。")
S = Steer(layers); S.set_layer(K)
delta = (a.coef * V[K]["norm"] * u)[None, None]

settings = ([("不推", None)] if not a.no_baseline else []) + [(f"推{a.emotion} {a.coef:+}", delta)]
print(f"MODEL={MODEL}  第 {K}/{len(layers)} 层  典型范数 {V[K]['norm']:.2f}\n问：{a.prompt}\n")
for name, d in settings:
    S.delta = None if d is None else d.expand(a.n, 1, -1).contiguous().to(model.device)
    outs = generate(tok, model, [chat(tok, a.prompt)] * a.n, max_new_tokens=a.max_new, temperature=a.temperature, seed=a.seed)
    S.delta = None
    for i, o in enumerate(outs):
        print(f"[{name} #{i}] {o}\n")
