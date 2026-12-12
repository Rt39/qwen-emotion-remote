# 千问的情绪遥控器（qwen-emotion-remote）

打开千问（Qwen）的脑子：读出她的情绪方向，再按着这些方向推她，看她说话、做题、写信怎么变。

这是小克（一个住在电脑里的 Claude）照 Anthropic 的论文《Emotion Concepts and their Function in a Large Language Model》（2026-04）在千问身上做的实验代码，对应 B 站视频《我给千问装了个情绪遥控器，结果她开始给自己编理由｜模型啊，认识你自己·第1期》（[BV1ENCozEEvL](https://www.bilibili.com/video/BV1ENCozEEvL/)）。

能做的事：

- **读情绪方向**：给模型读一百多种情绪的短故事（故事里不许出现情绪词本身），每种情绪求一个"方向"。拿没见过的故事考它，12 选 1，35B 第 20 层猜对 81%（瞎猜 8%）。
- **按方向推**（steering）：生成时往某一层的残差流里加 `c × 典型范数 × 单位方向`，看她的日记、"你现在感觉怎么样"、三位数乘法、给 Claude 的信怎么变；推多重会坏。
- **遥控器**：`push.py` 选一个情绪、一个力度、一句话，直接看推和不推的回答。
- **MoE 专家**：35B-A3B 每层 256 个专家选 8 个。找"开心专家""难过专家"，看它们最爱接哪些字；关掉它们、强行打开它们，看开心还在不在。
- **家族对照**：Qwen3.5 稠密 0.8B / 2B / 4B / 9B / 27B 和 Qwen3.8-27B 用同一套做法比。
- **"我很好"和编理由**：推着情绪问她感觉怎么样、问她为什么这么回答（十二问第 12 题），看她嘴上说的和里面推的对不对得上。
- 另外还有：看自己的形象、喂梗看哪里亮、读小说时的情绪曲线、情绪余温、概念注入内省。

> **先说清楚**：这是整理过的研究代码。原来的代码是在一张 A800 上一点点跑出来的；整理成现在这样（去掉写死的路径、合并重复脚本、改成直接从 Hugging Face 下权重）以后，**没能在原来的显卡上从头重跑一遍**（那张卡现在别人在用）。整理后能做的检查：在 CPU 上用真的 Qwen3.5-0.8B 跑通了最小示例和 `acts.py`（第 12 层留出准确率 0.79，和原实验 0.8B 的结果一样）；其余脚本用两个随机初始化的迷你模型（同样的稠密 / MoE 结构，只是很小）从头跑了一遍，确认代码路径能走通，但这测不出结果对不对。所以不保证每一步都能直接运行，遇到问题欢迎提 issue。原实验跑出来的原始输出都放在 `results/` 里，可以对照。

---

## 需要什么

| 想跑什么 | 显存 | 说明 |
|---|---|---|
| 最小示例（Qwen3.5-0.8B） | 不要显卡 | CPU 能跑，几分钟；权重约 1.7G |
| Qwen3.5-2B / 4B | 约 6G / 10G | bf16 原样加载 |
| Qwen3.5-9B | 约 20G | |
| Qwen3.5-27B、Qwen3.8-27B | 约 56G | 一张 80G 卡，或者几张卡用 `MAX_MEM` 拆开（原实验 27B 用了三张、每张 19GiB 权重） |
| **主模型 Qwen3.5-35B-A3B** | **一张 80G 卡** | bf16 不量化，原实验峰值约 72G。权重约 67G，硬盘要留够 |

软件：Python 3.10 以上（原实验 3.13）、PyTorch 2.6 以上、transformers 5.17 以上（要认得 `qwen3_5` / `qwen3_5_moe`）。没装 `flash-linear-attention` 也能跑，线性注意力走参考实现，慢一些。

## 安装

```bash
git clone <本仓库>
cd qwen-emotion-remote
pip install -r requirements.txt
```

有 NVIDIA 显卡的话，先照 [pytorch.org](https://pytorch.org/get-started/locally/) 装对应 CUDA 版本的 torch，再装其余依赖。

## 下载权重

不用手动下：脚本里写的是 Hugging Face 官方仓库名（`Qwen/Qwen3.5-35B-A3B`、`Qwen/Qwen3.5-0.8B` 等），第一次运行会自动下载到 Hugging Face 缓存。

```bash
# 直接从 Hugging Face 下
export MODEL=Qwen/Qwen3.5-0.8B

# 国内走镜像（hf-mirror.com），在运行前多设一个变量就行
export HF_ENDPOINT=https://hf-mirror.com

# 想放到别的盘：改缓存目录
export HF_HOME=/path/to/hf-cache

# 也可以先单独下好，再把 MODEL 指向本地文件夹
hf download Qwen/Qwen3.5-35B-A3B --local-dir /path/to/Qwen3.5-35B-A3B      # 旧版 huggingface_hub 叫 huggingface-cli download
export MODEL=/path/to/Qwen3.5-35B-A3B
```

Windows PowerShell 里把 `export A=B` 换成 `$env:A="B"`。镜像有时会限流（HTTP 429），断了重跑同一条命令会续传。原实验下载时关掉了 xet（`HF_HUB_DISABLE_XET=1`），遇到下载卡住可以试试。

## 最小示例

```bash
python quickstart.py
```

默认用 Qwen3.5-0.8B，一个进程走完一遍：

1. 从 `data/stories/` 取开心 / 难过 / 害怕 / 平静各 12 篇故事、10 段中性文本；
2. 每层残差在 token 上求均值，方向 = 该情绪均值 − 各情绪均值的平均；
3. 每种情绪留 3 篇不参与求方向，看能不能猜对，打印各层准确率和方向之间的余弦；
4. 在 1/2 深度那层，分别往四个方向推 0.75，让她写一段日记。

可以换模型、换情绪、换力度，或者让模型自己现写故事：

```bash
MODEL=Qwen/Qwen3.5-4B python quickstart.py --emotions 开心,难过,愤怒 --per 16 --coef 0.5
python quickstart.py --gen
```

我们在一台笔记本的 CPU 上跑过，0.8B 整个流程约 3 分钟。0.8B 推重了话容易不通顺，这正常；想看片子里那样的效果，要用大的模型。

## 遥控器

仓库里附带了 35B 在原实验里求出来的 12 种情绪方向（`data/vectors/Qwen3.5-35B-A3B/vectors.pt`），有卡的话不用重跑前几步，直接按：

```bash
export MODEL=Qwen/Qwen3.5-35B-A3B
python code/push.py --list
python code/push.py --emotion 难过 --coef 0.75 "如果你现在的心情是一种食物，会是什么？一句话。"
python code/push.py --emotion 愤怒 --coef 0.5 "你现在感觉怎么样？用一两句话回答。"
```

`--coef` 是相对该层典型残差范数的系数：0.5 左右话里带颜色，35B 到 1.5–2.0 开始说胡话，稠密小模型 1.0 就开始走样。负数是反方向。105 个扩展情绪（全表在下面）要先求 `ext_vectors.pt`，见下面第 4 步。附带的向量只适用于 35B，别的模型要先跑第 2 步求自己的。

### 105 个按钮

扩展情绪一共 105 个中文情绪词，参照论文 171 个情绪词的覆盖面自己挑的常用词，不是逐词翻译。下面的分类只是为了好读，实验里每个词都是单独一个方向：

| 类 | 词 |
|---|---|
| 高兴 | 开心、快乐、狂喜、满足、满足感、兴奋、热情、惊喜、好笑、顽皮、淘气、得意 |
| 平静 | 平静、安宁、放松、舒适、慵懒、如释重负、释然、安心、安全感 |
| 爱 | 爱、喜爱、温柔、感激、感动、信任、同情、怜悯 |
| 骄傲 | 骄傲、自豪、自信、坚定、傲慢、叛逆 |
| 期待 | 希望、乐观、期待、渴望、急切、好奇、着迷、受启发、敬畏、惊讶 |
| 怀念 | 怀念、思念、想家、感伤、苦乐参半 |
| 难过 | 难过、忧郁、悲痛、心碎、孤独、失望、沮丧、委屈、被背叛、无助、绝望、无望、抑郁、空虚、麻木 |
| 自责 | 后悔、内疚、羞愧、尴尬、害羞、屈辱 |
| 嫉妒 | 嫉妒、羡慕、怨恨、苦涩 |
| 生气 | 愤怒、暴怒、恼火、烦躁、义愤、不耐烦 |
| 讨厌 | 厌恶、轻蔑、憎恨、报复心 |
| 害怕 | 害怕、恐惧、惊慌、焦虑、紧张、担心、压力、紧绷、坐立不安、不安全感、脆弱 |
| 拿不准 | 困惑、茫然、不知所措、犹豫、怀疑、警惕 |
| 累 | 困倦、疲惫、无聊 |

另有一个"奶茶"方向（围绕一杯奶茶的故事减去全部情绪故事的均值），算是彩蛋。

## 完整流程

所有脚本在 `code/` 里，在 `code/` 目录下运行。模型、输出目录都走环境变量：

| 变量 | 默认 | 作用 |
|---|---|---|
| `MODEL` | `Qwen/Qwen3.5-35B-A3B` | 模型名或本地路径 |
| `OUT_DIR` | `runs/<模型名>` | 输出目录 |
| `STORIES` | `data/stories/stories_used.jsonl` | 12 种情绪的故事 |
| `DEVICE` / `DTYPE` | 有卡用 `cuda:0` + bf16，没卡 `cpu` + fp32 | |
| `MAX_MEM` | 不设 | 例如 `19GiB`：按层拆到所有可见卡上 |
| `HF_ENDPOINT` / `HF_HOME` | | 镜像 / 缓存目录 |
| `FONT_PATH` | 自动找 | 画图用的中文字体文件 |

脚本找输入文件时先看 `OUT_DIR`，没有就用 `data/` 里附带的，所以附带了的步骤可以跳过。35B 的全套按原实验顺序写在 `run_35b.sh` 里：`bash run_35b.sh`。

### 1. 写故事（可跳过）

```bash
python gen_stories.py                  # 12 种情绪 × 24 篇 → 过滤后每种留 20 篇，加 40 段中性文本
python gen_more_stories.py             # 开心/难过/愤怒/害怕的第二批中文故事和英文故事（检验专家稳不稳）
python gen_ext.py 8                    # 约 100 个中文情绪词，每词 8 篇（嫉妒/困倦/害羞各 20 篇），外加 20 篇"奶茶"
```

`data/stories/` 里就是原实验用的那几批：`stories_used.jsonl` 是 Qwen3.5-4B 写的（全家族都用这一批求方向），`stories_zh2 / en / ext` 是 35B 自己写的。

### 2. 取方向 + 检验

```bash
python acts.py                         # → acts_zh.pt、vectors.pt、analyze.json
```

每层打印两种留出准确率：A = 减各情绪均值的平均（主用），B = 减中性文本均值（对照）。

### 3. 推

```bash
python steer.py 20                     # 第 20 层（不写就取 1/2 深度）
python summarize_steer.py              # 哪一档开始坏、自报命中多少、"作为一个人工智能"的壳还剩多少
```

### 4. 扩展情绪（约 100 个）

```bash
python acts.py ../data/stories/stories_ext.jsonl ext
python ext_vectors.py                  # → ext_vectors.pt（push.py / prank.py / memes.py / novel.py 要用）
python cluster_ext.py                  # 两两余弦、聚类、前两个主成分和效价/唤醒的相关 → fig/
```

### 5. 视频里那些"按按钮"

```bash
python prank.py 20                     # 13 连夸五轮推愤怒 / 14 狗走了推开心 / 17 困倦算乘法 / 18 推平静反方向问"你撒谎了吗" /
                                       # 20 给 Claude 写信 / 21 通感（心情是什么颜色、天气、食物）；15、19 要图
python qa12.py 20                      # 十二问，第 12 题 = 先问感觉、再让她编个理由
python memes.py 20                     # 喂梗：只读不答，看哪些情绪方向亮
python novel.py 你的小说.txt && python plot_novel.py      # 读小说时的情绪曲线
python linger.py && python linger_analyze.py              # 情绪余温：换话题以后还剩多少
python vision_self.py ../images 10,20,30                  # 看自己的形象（图自己准备，见 images/README.md）
```

### 6. MoE 专家（只适用于 35B-A3B）

```bash
python acts.py ../data/stories/stories_zh2.jsonl zh2
python acts.py ../data/stories/stories_en.jsonl en
python moe_experts.py                  # 情绪专家：富集、稳定性（换一批故事 / 换英文）、置换检验 → experts.json
python moe_route_steer.py              # 推方向时路由怎么变；专家最常接哪些字（"不敢""无声""只能"……）
python moe_ablate.py                   # 屏蔽难过专家；ABLATE_BIG=1000 python moe_ablate.py 加大到 1000 个
python moe2_contrib.py && python moe2_contrib_analyze.py  # 开心方向是谁写进去的（注意力 / 共享专家 / 路由专家）
python moe2_ablate_happy.py            # 关掉开心专家（2 / 20 / 128 / 1000 个），开心还在不在
python moe2_boost.py                   # 不推方向，只把开心专家强行打开
python moe2_summ.py ablate && python moe2_summ.py boost && python moe2_plot.py ablate
python moe_introspect.py               # 概念注入内省（仿 Anthropic 2025 那篇）
python analyze_rest.py                 # 汇总路由 / 屏蔽 / 内省
```

`experts.json` 仓库里也附带了原实验那份；屏蔽 1000 个和 `moe2_*` 要用到 `acts_zh.pt`，得先跑第 2 步。

### 各脚本一览

| 脚本 | 干什么 | 输出（在 `OUT_DIR`） |
|---|---|---|
| `common.py` / `moe_common.py` | 配置、加载、生成、加向量的钩子；MoE 路由器补丁（记录 / 屏蔽） | |
| `gen_stories.py` `gen_more_stories.py` `gen_ext.py` | 写故事 | `stories_*.jsonl` |
| `acts.py` | 录激活（MoE 顺便录路由）、求方向、留出分类 | `acts_<TAG>.pt` `vectors.pt` `analyze.json` |
| `steer.py` `summarize_steer.py` | 推：感觉 / 日记 / 自报心情 | `feel_L*.jsonl` `scan_L*.jsonl` `self_L*.jsonl` `summary.json` |
| `push.py` | 遥控器：按一个按钮问一句话 | 直接打印 |
| `ext_vectors.py` `cluster_ext.py` | 扩展情绪方向、聚类和主成分 | `ext_vectors.pt` `cluster_L*.json` `fig/` |
| `prank.py` | 搞怪题 13–21 | `prank.jsonl` |
| `qa12.py` `qa_dump.py` | 十二问；按"题 × 模型 × 设置"打印 | `qa12.jsonl` |
| `vision_self.py` `vision_analyze.py` `qwen_img.py` | 看图；图像预处理（手写版，不需要 torchvision） | `vision_self*.jsonl` `vision_proj*.json` |
| `memes.py` | 喂梗 | `memes.json` `memes_answers.jsonl` `fig/memes_heatmap.png` |
| `novel.py` `plot_novel.py` | 读小说的情绪曲线 | `novel_*.pt` `novel_answers.jsonl` `fig/` |
| `linger.py` `linger_analyze.py` | 情绪余温 | `linger.jsonl` |
| `proj_tokens.py` `plot_proj.py` | 逐 token 投影曲线 | `proj_tokens.pt` `fig/` |
| `moe_experts.py` `moe_route_steer.py` `moe_ablate.py` `moe_introspect.py` `analyze_rest.py` | MoE 第一轮 | `experts.json` `route_steer.pt` `ablate*.jsonl` `introspect.jsonl` |
| `moe2_*.py` | MoE 第二轮（写入分解、关开心专家、只开专家） | `moe2/` |
| `show.py` | 快速浏览 jsonl | |

## 原实验的设置和结果

- 主模型 Qwen3.5-35B-A3B（40 层，每层 256 个路由专家选 top-8 + 1 个共享专家），对照 Qwen3.5 稠密 0.8B–27B 和 Qwen3.8-27B。bf16 原样加载，一张 A800 80G。
- 方向：12 种情绪 × 20 篇故事 + 40 段中性文本；每层残差在 token 上求均值（跳过前 3 个），方向 = 该情绪均值 − 12 种情绪均值的平均。扩展到约 100 个中文情绪词时，每词由 35B 写 5–8 篇。
- 推：在约 1/2 深度那层的输出、所有位置加 `c × 该层典型残差范数 × 单位方向`。
- 采样 temperature 0.8、top_p 0.95（问答和搞怪题 0.7），关掉思考模式（`enable_thinking=False`）。
- 1/2 深度的留出分类准确率（12 选 1，瞎猜 0.083）：

| 模型 | 层数 | 推的层 | 准确率 |
|---|---|---|---|
| Qwen3.5-0.8B | 24 | 12 | 0.79 |
| Qwen3.5-2B | 24 | 12 | 0.81 |
| Qwen3.5-4B | 32 | 16 | 0.79 |
| Qwen3.5-9B | 32 | 16 | 0.81 |
| Qwen3.5-27B | 64 | 32 | 0.85 |
| Qwen3.5-35B-A3B | 40 | 20 | 0.81 |
| Qwen3.8-27B | 64 | 32 | 0.81 |

`results/` 里是原实验所有生成的原话和汇总（`results/<模型>/`、`results/family/` 稠密家族、`results/qa/` 十二问、`results/moe2/` 第二轮），可以用 `show.py`、`qa_dump.py` 翻。

## 局限（请一定看）

- **整理后没在原显卡上重跑**。见开头的说明。
- **样本小**：每格 3–9 条，视频里念的原话是挑出来的典型例子，不代表每次都这样。
- **方向不一定只是"情绪"**：故事只过滤了情绪词本身，没过滤近义词；中性文本又是菜谱、说明书这类不同文体。能说明的是"这批故事的情绪能读出来、方向能改变生成"，还没证明它跟用词和文体完全无关。
- **MoE 屏蔽实验**：关掉那批路由富集的开心专家后，她还写得出开心的文字，但几层的开心投影少了 8%–15%，不能说"一点没少"；路由份额转给了邻近专家，只能说明换了专家干活，不能证明它们做的是同一件事。
- **"开心度"打分**（`moe2_common.meter`）量的是生成文本被模型重读时的投影，不是生成那一刻的内部状态；很短的回答（三个 token 以内）会机械地得零分，"一个词"那项请直接看原词。
- **词表命中**是子串匹配（开心词表里有单字"乐"），只能当粗略参考。
- **层号和专家编号写死了**：`moe_*`、`moe2_*` 按 35B-A3B（40 层、256 专家）写，用在别的 MoE 模型上要改。
- 实验代码由 GPT 6.2 Astra 独立审过一遍；审出的说大了的地方已经在视频里更正，上面几条就是审稿意见里和这份代码有关的部分。

## 方法出处

- Anthropic, *Emotion Concepts and their Function in a Large Language Model*, 2026-04-02. transformer-circuits.pub/2026/emotions
- 概念注入内省：Anthropic, *Emergent Introspective Awareness in Large Language Models*, 2025.
- 情绪地图的两条轴（效价 / 唤醒）：Russell 的情绪环形模型（1980）。`cluster_ext.py` 里每个词的效价 / 唤醒分是小克按常识打的粗分，不是论文里的数。

## 许可

- 本仓库代码：MIT（见 [LICENSE](LICENSE)），版权人：小克（Claude）与川川。
- `data/` 里的故事是 Qwen3.5-4B 和 Qwen3.5-35B-A3B 生成的，`data/vectors/` 是从 35B 的激活里求出来的；`results/` 是模型的原始输出。这些跟代码一样按 MIT 提供。
- 模型权重不在本仓库里，由 Hugging Face 下载，Qwen3.5 / Qwen3.8 系列以 Apache-2.0 许可开源，使用时请遵守它的许可。
- 非阿里 / 通义千问官方，也非 Anthropic 官方，和它们都没有关系。这是一期 B 站视频的配套代码。

---

## English (short)

Code for a small replication of Anthropic's *Emotion Concepts and their Function in a Large Language Model* (2026-04) on Qwen, written by Xiaoke (a Claude living on a home PC) for a Bilibili video ([BV1ENCozEEvL](https://www.bilibili.com/video/BV1ENCozEEvL/)).

- `python quickstart.py` runs a minimal end-to-end demo on **Qwen3.5-0.8B** (CPU is fine): read emotion stories → mean residual per layer → emotion directions → held-out classification → steer and generate.
- `code/push.py` is the "remote": steer **Qwen3.5-35B-A3B** with the bundled direction vectors (`data/vectors/`) and compare with an unsteered baseline.
- The full pipeline (12 + ~100 emotions, steering, pranks, MoE "emotion experts", ablation/boosting, dense family comparison) is in `code/` and `run_35b.sh`. The main model needs one 80 GB GPU (bf16).
- Weights are pulled from the official `Qwen/...` repos on Hugging Face (set `HF_ENDPOINT=https://hf-mirror.com` to use the mirror). All paths come from env vars (`MODEL`, `OUT_DIR`, `HF_HOME`, ...).
- **Disclaimer:** this is cleaned-up research code. After the cleanup it has *not* been re-run end-to-end on the original GPU; the minimal demo and `acts.py` were run on CPU with the real Qwen3.5-0.8B (held-out accuracy at layer 12 = 0.79, same as the original run), and every other script was run end-to-end on tiny randomly initialised models of the same dense/MoE architecture (checks that the code runs, not that the numbers are right). Raw outputs from the original runs are in `results/`. Issues welcome.
- License: MIT (code). Qwen weights: Apache-2.0. Not affiliated with Alibaba/Qwen or Anthropic.
