#!/bin/bash
# 照原实验的顺序把 Qwen3.5-35B-A3B 全部跑一遍（一张 80G 卡，几个小时；原实验分几天、断断续续跑完的）。
# 用法: bash run_35b.sh [起始阶段号]      例: bash run_35b.sh 6   从第 6 阶段续跑
# 每个阶段的输出在 $OUT_DIR（默认 runs/Qwen3.5-35B-A3B），日志 $OUT_DIR/logs/s<阶段>_<名字>.log。
# 看图（阶段 3、8 的一部分）要先在 images/ 放图，见 images/README.md；没图会跳过那几题。
set -u
cd "$(dirname "$0")/code"
export MODEL=${MODEL:-Qwen/Qwen3.5-35B-A3B}
export OUT_DIR=${OUT_DIR:-$(cd .. && pwd)/runs/Qwen3.5-35B-A3B}
export PYTHONUNBUFFERED=1
PY=${PY:-python}
K=20            # 推的层：40 层的 1/2 深度
START=${1:-1}
mkdir -p "$OUT_DIR/logs"
ST=../data/stories
st() {  # 阶段号 名字 命令...
  local n=$1 name=$2; shift 2
  if [ "$n" -lt "$START" ]; then return; fi
  echo "[$(date +%T)] stage $n $name start"
  "$@" > "$OUT_DIR/logs/s${n}_${name}.log" 2>&1
  local rc=$?
  echo "[$(date +%T)] stage $n $name exit $rc"
}
# 1 录激活、求 12 种情绪方向、留出分类
st 1 acts        $PY acts.py $ST/stories_used.jsonl zh
# 2 推：feel / scan / self
st 2 steer       $PY steer.py $K
st 2 summarize   $PY summarize_steer.py
# 3 看自己的形象（要图）
st 3 vision      $PY vision_self.py ../images 10,20,30
st 3 visionlab   env QSET=labeled $PY vision_self.py ../images 10,20,30
# 4 第二批故事（zh2 / en）和扩展情绪故事：仓库里附带了原实验那几批，想自己重写把下面两行的注释去掉
# st 4 gen2      $PY gen_more_stories.py
# st 4 genext    $PY gen_ext.py 8 96
# 5 录 zh2 / en / ext 的激活，求约 100 个扩展情绪方向
st 5 actszh2     $PY acts.py $ST/stories_zh2.jsonl zh2
st 5 actsen      $PY acts.py $ST/stories_en.jsonl en
st 5 actsext     $PY acts.py $ST/stories_ext.jsonl ext
st 5 extvec      $PY ext_vectors.py
st 5 cluster     $PY cluster_ext.py "$OUT_DIR" $K
# 6 搞怪题（夸五轮推愤怒、狗走了推开心、困倦算乘法、写信推嫉妒、通感……）
st 6 prank       $PY prank.py $K ../images
# 7 情绪专家（CPU）
st 7 experts     $PY moe_experts.py
# 8 喂梗、情绪余温、逐 token 投影
st 8 memes       $PY memes.py $K
st 8 linger      $PY linger.py
st 8 lingersum   $PY linger_analyze.py
st 8 projtok     $PY proj_tokens.py ../images $K $K
st 8 plotproj    $PY plot_proj.py
# 9 推向量时路由怎么变、屏蔽难过专家（128 个 / 1000 个）、概念注入内省、塞奶茶
st 9 routesteer  $PY moe_route_steer.py
st 9 ablate      $PY moe_ablate.py
st 9 ablatebig   env ABLATE_BIG=1000 $PY moe_ablate.py
st 9 introspect  $PY moe_introspect.py
st 9 prank16     env TASKS=16 PRANK_TAG=_16 $PY prank.py $K ../images
st 9 rest        $PY analyze_rest.py
# 10 十二问（第 12 题 = 编理由）
st 10 qa         $PY qa12.py $K
# 11 第二轮：开心是谁写进去的、关开心专家、只开专家不推方向
st 11 contrib    $PY moe2_contrib.py
st 11 contribsum $PY moe2_contrib_analyze.py
st 11 ablatehap  $PY moe2_ablate_happy.py
st 11 boost      $PY moe2_boost.py
st 11 summ1      $PY moe2_summ.py ablate
st 11 summ2      $PY moe2_summ.py boost
st 11 plots      bash -c "$PY moe2_plot.py contrib; $PY moe2_plot.py ablate; $PY moe2_plot.py boost"
# 读小说要你自己给文本，不在这里跑：python novel.py 你的小说.txt && python plot_novel.py
echo "[$(date +%T)] all done"
