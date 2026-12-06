"""快速浏览 jsonl。用法: python show.py file.jsonl [宽度]"""
import sys, json
sys.stdout.reconfigure(encoding="utf-8")
W = int(sys.argv[2]) if len(sys.argv) > 2 else 110
for l in open(sys.argv[1], encoding="utf-8"):
    r = json.loads(l)
    t = r["text"].replace("\n", " / ")
    print(f"[{r['emotion']} {r['coef']:+} s{r['sample']}] {t[:W]}")
