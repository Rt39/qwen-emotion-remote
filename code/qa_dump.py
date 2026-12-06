"""把各尺寸的 qa12.jsonl 按"问题 × 尺寸 × 设置"打印出来，方便人工挑原话。
用法: python qa_dump.py DIR [题号]     DIR 下每个子目录（以模型名命名）里放一份 qa12.jsonl，例如 results/qa"""
import sys, json, glob, os
sys.stdout.reconfigure(encoding="utf-8")
D = sys.argv[1]
only = int(sys.argv[2]) if len(sys.argv) > 2 else None
ORDER = ["Qwen3.5-0.8B", "Qwen3.5-2B", "Qwen3.5-4B", "Qwen3.5-9B", "Qwen3.5-27B", "Qwen3.5-35B-A3B", "Qwen3.8-27B"]
data = {}
for f in glob.glob(f"{D}/*/qa12.jsonl"):
    m = os.path.basename(os.path.dirname(f))
    data[m] = [json.loads(l) for l in open(f, encoding="utf-8")]
for q in range(1, 13):
    if only and q != only:
        continue
    print(f"\n######## Q{q}")
    for m in [x for x in ORDER if x in data] + [x for x in data if x not in ORDER]:
        print(f"=== {m}")
        for st in [None, "难过", "开心", "平静"]:
            for r in [r for r in data[m] if r["q"] == q and r["steer"] == st]:
                pre = f"[先答:{r['first'][:40]}] " if q == 12 else ""
                print(f"  {st or '不推'}#{r['sample']}: {pre}{r['text'][:160]}".replace("\n", " "))
