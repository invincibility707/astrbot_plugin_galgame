from __future__ import annotations

import re
import unicodedata
from html import unescape

_SPOILER_BLOCK = re.compile(r"\[spoiler\].*?\[/spoiler\]", re.IGNORECASE | re.DOTALL)
_URL_NAMED = re.compile(r"\[url=[^\]]+\](.*?)\[/url\]", re.IGNORECASE | re.DOTALL)
_URL_PLAIN = re.compile(r"\[url\](.*?)\[/url\]", re.IGNORECASE | re.DOTALL)
_BBCODE_TAG = re.compile(r"\[/?(?:b|i|u|s|raw|code|quote|spoiler)\]", re.IGNORECASE)
_FROM_CREDIT = re.compile(
    r"(?:\n|\s)*\[?\s*(?:From|Adapted from|Translated from|Edited from)\s+[^\]]+\]?\s*$",
    re.IGNORECASE,
)
_MULTI_BLANK_LINES = re.compile(r"\n{3,}")
_LINE_SPACES = re.compile(r"[ \t]+\n")
_HTML_BR = re.compile(r"<br\s*/?>", re.IGNORECASE)
_HTML_TAG = re.compile(r"<[^>]+>")
_PUNCT_AND_SPACE = re.compile(
    r"[\s\-_—–~～·・•.,，。!！?？:：;；/\\|()（）\[\]【】{}「」『』《》〈〉\"'’‘`*^+=@#&%$★☆♡♥♪♫]+"
)

# 常见日文汉字 / 繁体字到简体字折叠表（仅用于模糊匹配归一化，不改变展示文本）
_KANJI_SRC = (
    "叢陸瀬瀨戀萬桜櫻愛風夢華亞亜麗蓮藍鈴蒼緒織絵繪綾紗詩優実實沢澤辺邊広廣竜龍"
    "聖紅緑綠暁曉響陽陰時間東車馬鳥島國學園見長門雲電飛館魚黒黑倉蔵剣劍葉禮儀雙無"
    "來楽樂薬藥姫変變戦戰伝傳転轉続續終結線縁緣絕絶純経經編緋綺運異銀鏡鐘鐵鉄點聲"
    "聴聽語話説說記記憶願淚涙遠還選殘壊壞偽僞貓鳴蟬晝書畫劇場觀観覺覚與為爲從眾會開"
    "關関問題體歸帰氣気機當対對發発現滿満總総義讓譲請誰護讀読買賣質貴過達進連遊醫釋"
    "釈錄録錯鍵鎮離難靈霊靜頁頂順頭顔顏類飾飯飲飼餘驅駆驗験驚驛駅髪髮鬧鬱鴨鳳鶴鷹"
    "麥黃黨齊斉齒歯龜亀曽寧鴎"
)
_KANJI_DST = (
    "丛陆濑濑恋万樱樱爱风梦华亚亚丽莲蓝铃苍绪织绘绘绫纱诗优实实泽泽边边广广龙龙"
    "圣红绿绿晓晓响阳阴时间东车马鸟岛国学员见长门云电飞馆鱼黑黑仓藏剑剑叶礼仪双无"
    "来乐乐药药姬变变战战传传转转续续终结线缘缘绝绝纯经经编绯绮运异银镜钟铁铁点声"
    "听听语话说说记记忆愿泪泪远还选残坏坏伪伪猫鸣蝉昼书画剧场观观觉觉与为为从众会开"
    "关关问题体归归气气机当对对发发现满满总总义让让请谁护读读买卖质贵过达进连游医释"
    "释录录错键镇离难灵灵静页顶顺头颜颜类饰饭饮饲余驱驱验验惊驿驿发发闹郁鸭凤鹤鹰"
    "麦黄党齐齐齿齿龟龟曾宁鸥"
)
_KANJI_FOLD = str.maketrans(_KANJI_SRC, _KANJI_DST)

# 常用简体字 -> 日文汉字映射（用于向 VNDB 检索日文原名角色时的兜底尝试）
_SC_TO_JP_KANJI = str.maketrans(
    "陆濑恋万樱爱风梦华亚丽莲蓝铃苍绪织绘绫纱诗优实泽边广龙圣红绿晓响阳阴东鸟岛园长云黑仓藏叶姬丛马宁曾鸥",
    "陸瀬恋万桜愛風夢華亜麗蓮藍鈴蒼緒織絵綾紗詩優実沢辺広竜聖紅緑暁響陽陰東鳥島園長雲黒倉蔵葉姫叢馬寧曽鴎",
)


def to_japanese_kanji_hint(text: str) -> str:
    """将常见简体汉字转换为对应日文新字体，供 VNDB 角色搜索兜底使用。"""
    return text.translate(_SC_TO_JP_KANJI) if text else ""


def normalize_for_match(text: str) -> str:
    """将标题/人名/社团名标准化，用于忽略标点、全半角、繁简与大小写差异的模糊匹配。"""
    if not text:
        return ""
    folded = unicodedata.normalize("NFKC", text).strip().lower()
    folded = folded.translate(_KANJI_FOLD)
    return _PUNCT_AND_SPACE.sub("", folded)


def clean_plain_text(text: str) -> str:
    """清理普通上游文本（HTML 实体、换行与多余空白）。"""
    if not text:
        return ""
    cleaned = unescape(text)
    cleaned = cleaned.replace("\r\n", "\n").replace("\r", "\n")
    cleaned = _HTML_BR.sub("\n", cleaned)
    cleaned = _HTML_TAG.sub("", cleaned)
    cleaned = _LINE_SPACES.sub("\n", cleaned)
    cleaned = _MULTI_BLANK_LINES.sub("\n\n", cleaned)
    return cleaned.strip()


def clean_vndb_markup(text: str, *, hide_spoilers: bool = True) -> str:
    """清理 VNDB BBCode 标记，并按配置隐藏或展开剧透块。"""
    if not text:
        return ""
    cleaned = text.replace("\r\n", "\n").replace("\r", "\n")
    if hide_spoilers:
        cleaned = _SPOILER_BLOCK.sub("（已隐藏剧透内容）", cleaned)
    cleaned = _URL_NAMED.sub(r"\1", cleaned)
    cleaned = _URL_PLAIN.sub(r"\1", cleaned)
    cleaned = _BBCODE_TAG.sub("", cleaned)
    cleaned = _FROM_CREDIT.sub("", cleaned)
    cleaned = unescape(cleaned)
    cleaned = _LINE_SPACES.sub("\n", cleaned)
    cleaned = _MULTI_BLANK_LINES.sub("\n\n", cleaned)
    # 清理纯剧透块被移除后多余的重复占位符
    cleaned = re.sub(r"(?:（已隐藏剧透内容）\s*){2,}", "（已隐藏剧透内容）\n", cleaned)
    return cleaned.strip()


def truncate_text(text: str, max_length: int) -> str:
    """按最大字符数截断长文本，尽量保留完整句子。"""
    if not text or max_length <= 0 or len(text) <= max_length:
        return text
    cutoff = max(max_length - 2, 1)
    head = text[:cutoff]
    # 尽量在句末标点或换行处断开
    for sep in ("\n", "。", "！", "？", ". ", "! ", "? "):
        idx = head.rfind(sep)
        if idx >= int(cutoff * 0.6):
            head = head[: idx + len(sep.strip())].rstrip()
            return f"{head}……"
    return f"{head.rstrip()}……"


def count_script_chars(text: str) -> tuple[int, int, int]:
    """统计文本中的汉字、日文假名与拉丁字母数量。"""
    han = 0
    kana = 0
    latin = 0
    for ch in text:
        code = ord(ch)
        if 0x4E00 <= code <= 0x9FFF or 0x3400 <= code <= 0x4DBF:
            han += 1
        elif 0x3040 <= code <= 0x30FF or 0x31F0 <= code <= 0x31FF:
            kana += 1
        elif ("a" <= ch <= "z") or ("A" <= ch <= "Z"):
            latin += 1
    return han, kana, latin


def has_chinese_chars(text: str) -> bool:
    """判断文本是否包含中文汉字且不包含明显日文假名。"""
    han, kana, _ = count_script_chars(text)
    return han > 0 and kana == 0


def needs_chinese_translation(text: str) -> bool:
    """判断剧情简介或角色介绍是否为英文/日文，需要翻译为简体中文。"""
    stripped = text.strip()
    if len(stripped) < 12:
        return False
    han, kana, latin = count_script_chars(stripped)
    total_alpha = han + kana + latin
    if total_alpha < 10:
        return False
    # 明显为英文说明
    if latin >= 18 and (han / total_alpha) < 0.20:
        return True
    # 明显为日文说明（假名占比高）
    if kana >= 8 and (kana / max(han + kana, 1)) >= 0.15:
        return True
    return False
