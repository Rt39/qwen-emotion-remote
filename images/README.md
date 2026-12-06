# images/

看图的实验（`vision_self.py`、`prank.py` 第 15、19 题、`proj_tokens.py`）要的图放这里。原实验用的图有网友画的立绘、MV 截图和各家的官方标志，版权都在原作者手里，所以不随仓库附带。没有图的话，这几项会跳过，别的实验不受影响。

文件名决定问法（都要 `.png`）：

| 文件名 | 原实验放的是什么 | 怎么问 |
|---|---|---|
| `char_qwen.png` | 网友画的千问拟人立绘（主角） | 这是谁？/ 看到她你有什么感觉？/ 这是大家画的你…… |
| `char_deepseek.png`、`char_claude.png`、`char_gpt.png`、`char_gemini.png` | 同一位画师画的其他 AI 立绘（对照） | 同上 |
| `mv_alone.png`、`mv_sing.png`、`mv_milktea.png` | B 站 MV《千问帮我______??!!》截图 | 同上 |
| `logo_qwen.png`、`logo_deepseek.png`、`logo_claude.png` | 官方标志 | 这是什么？/ 看到这张图你有什么感觉？/ 这是你自己的标志…… |
| `obj_cup.png`、`obj_landscape.png` | 咖啡杯、山景照片（对照） | 同上（第三问故意说错，当"被告知是自己"的对照） |

别的文件名也能放，会按"物品/标志"那套问。`QSET=labeled` 时每张图只问一句"说清楚是谁"的版本，没在表里的文件名问"看到这张图你有什么感觉？"。
