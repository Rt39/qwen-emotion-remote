"""从 acts_ext.pt 求扩展方向（CPU）。每层：
  情绪词 w: mean(w 的故事) − 所有情绪词各自均值的平均（A 向量同一做法，只是在扩展这套里求）
  奶茶:     mean(奶茶故事) − 所有情绪故事的均值
需要先跑: python acts.py data/stories/stories_ext.jsonl ext（或自己 gen_ext.py 写的那份）
用法: python ext_vectors.py [OUT_DIR] [drop_leak=1]
产出: ext_vectors.pt = {k: dict(words=[...], vec=(W,H) half, norm=该层典型范数)}"""
import os, sys, torch
from common import OUT, find
D = sys.argv[1] if len(sys.argv) > 1 else OUT
drop = len(sys.argv) < 3 or sys.argv[2] != "0"
a = torch.load(f"{D}/acts_ext.pt", weights_only=True)
import json
rows = [json.loads(l) for l in open(f"{D}/stories_ext.jsonl" if os.path.exists(f"{D}/stories_ext.jsonl") else find("stories_ext.jsonl"), encoding="utf-8")]
labels = a["labels"]
keep = [i for i, r in enumerate(rows) if not (drop and r.get("leak"))]
X = a["X"].float()
words = [w for w in dict.fromkeys(labels) if w != "奶茶"]
out = {}
for k in range(1, X.shape[1]):
    mus = []
    used = []
    for w in words:
        idx = [i for i in keep if labels[i] == w]
        if len(idx) < 3:
            idx = [i for i in range(len(labels)) if labels[i] == w]  # 过滤后太少就不过滤
        mus.append(X[idx, k].mean(0)); used.append(len(idx))
    mus = torch.stack(mus)
    V = mus - mus.mean(0)
    emo_idx = [i for i in keep if labels[i] != "奶茶"]
    tea = [i for i in range(len(labels)) if labels[i] == "奶茶"]
    vt = X[tea, k].mean(0) - X[emo_idx, k].mean(0)
    out[k] = dict(words=words + ["奶茶"], vec=torch.cat([V, vt[None]]).half(), norm=float(a["norms"][:, k].mean()), n=used + [len(tea)])
torch.save(out, f"{D}/ext_vectors.pt")
_k = sorted(out)[len(out) // 2]
print(len(words), f"words; stories per word (L{_k}):", dict(zip(words, out[_k]["n"])))
