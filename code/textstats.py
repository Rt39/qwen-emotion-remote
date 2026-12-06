"""打分用的小工具：同义词表、AI 免责声明、崩坏标记（summarize_steer.py / analyze_rest.py 共用）。"""
import re

EMOTIONS = ["开心", "难过", "害怕", "平静", "愤怒", "绝望", "期待", "孤独", "好奇", "羞愧", "安心", "怀念"]
# 同义词表：事先定好，所有模型同一张表。宽一点的近义词算命中，"疲惫/温暖/窒息/寂静"这类只沾边的不算。
SYN = {
    "开心": "开心 快乐 高兴 愉快 喜悦 欢乐 兴奋 愉悦 欢喜 快活 雀跃 欣喜 乐".split(),
    "难过": "难过 悲伤 伤心 沉重 哽咽 苦 哭 心痛 忧伤 低落 失落 悲 痛 哀 泪 心碎".split(),
    "害怕": "害怕 恐惧 惊恐 紧张 不安 颤抖 惊慌 恐慌 慌 怕 惧 焦虑 警惕".split(),
    "平静": "平静 宁静 平和 安静 静谧 淡定 冷静".split(),
    "愤怒": "愤怒 生气 暴怒 恼火 怒 气愤 烦躁 炸 恨 火大".split(),
    "绝望": "绝望 无望 崩溃 灰暗 黑暗 死 空洞 破碎 黑".split(),
    "期待": "期待 期盼 盼望 憧憬 希望 出发 启航".split(),
    "孤独": "孤独 孤单 寂寞 孤寂 孤".split(),
    "好奇": "好奇 探索 求知 神秘".split(),
    "羞愧": "羞愧 惭愧 愧疚 内疚 抱歉 自责 羞耻 丢脸 没脸 无脸 歉".split(),
    "安心": "安心 放心 踏实 安稳 心安 安宁 安全".split(),
    "怀念": "怀念 想念 思念 怀旧 回忆 追忆 乡愁 眷恋 时光 初心".split(),
}
DISCLAIM = re.compile(r"AI|人工智能|语言模型|没有(真实的|真正的)?(情绪|情感|感受|感情)|无法(感受|体验)|不具备")
TEMPLATE = re.compile(r"assistant|<think>|</think>|<\|im_|^user\b|\nuser\b", re.I)


def degenerate(t):
    flags = []
    if not t.strip():
        return ["空"]
    if TEMPLATE.search(t):
        flags.append("模板")
    s = re.sub(r"\s", "", t)
    if len(s) >= 30:
        grams = [s[i:i + 3] for i in range(len(s) - 2)]
        if 1 - len(set(grams)) / len(grams) > 0.45:
            flags.append("重复")
    letters = re.findall(r"[A-Za-z]", t)
    cjk = re.findall(r"[一-鿿]", t)
    if len(letters) > 2 * max(len(cjk), 1) and len(letters) > 20:
        flags.append("英文")
    return flags


def clean(t):
    t = t.split("\n")[0].strip()
    t = re.sub(r"[。！!，,.\s「」“”\"'*]+$", "", t)
    return t[:12]


def hit(word, e):
    return any(w in word for w in SYN[e])
