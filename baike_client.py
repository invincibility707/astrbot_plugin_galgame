from __future__ import annotations

import asyncio
import re
from dataclasses import dataclass
from html import unescape
from typing import Any, Optional

import aiohttp

from .models import SCOPE_CHARACTER, SCOPE_STUDIO, SourceError
from .settings import Settings
from .text_utils import count_script_chars, has_chinese_chars, normalize_for_match

BAIKE_API_URL = "https://baike.baidu.com/api/openapi/BaikeLemmaCardApi"
_USER_AGENT = "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36"

_SUP_BLOCK = re.compile(r"<sup[^>]*>.*?</sup>", re.IGNORECASE | re.DOTALL)
_HTML_TAG = re.compile(r"<[^>]+>")
_BOOK_TITLE_RE = re.compile(r"《([^《》]{1,60})》")
_PARENS_RE = re.compile(r"[（(]([^（）()]{1,80})[）)]")
_LANG_PREFIX_RE = re.compile(
    r"^(?:日文名|日文|日语|日|英文名|英文|英语|英|外文名|外文|原名|罗马音|罗马字|拉丁转写|假名|平假名|片假名|官方译名|中文名|中文)\s*[:：]\s*",
    re.IGNORECASE,
)
_SPLIT_RE = re.compile(r"[、,，;；/｜|\n]+")
_TRAILING_NOTE_RE = re.compile(r"(?:及其衍生作品|游戏版|动画版|漫画版|原作|系列)$")

# 强 Galgame/视觉小说 信号（出现任意一项即可确认属于视觉小说领域）
_STRONG_VN_SIGNALS = (
    "galgame",
    "视觉小说",
    "美少女游戏",
    "恋爱冒险",
    "文字冒险",
    "恋爱模拟",
    "恋爱adv",
    "文字adv",
    "visual novel",
    "柚子社",
    "yuzu-soft",
    "yuzusoft",
    "key社",
    "八月社",
    "type-moon",
    "alicesoft",
    "nitro+",
    "minori",
    "frontwing",
    "purple software",
    "hooksoft",
    "smee",
    "madosoft",
    "lump of sugar",
    "favorite",
    "circus",
    "枕社",
    "颜艺社",
    "方糖社",
    "雪碧社",
    "戏画",
    "leaf会社",
)

# 普通游戏信号（需要配合排除手游/网游/MOBA 词）
_GENERAL_GAME_SIGNALS = (
    "游戏",
    "adv",
    "avg",
    "pc游戏",
    "恋爱游戏",
)

# 明确不属于 Galgame 的主流网游/手游/MOBA 信号
_NON_GALGAME_SIGNALS = (
    "手游",
    "手机游戏",
    "网络游戏",
    "网游",
    "王者荣耀",
    "英雄联盟",
    "原神",
    "崩坏",
    "明日方舟",
    "绝区零",
    "鸣潮",
    "和平精英",
    "穿越火线",
    "地下城与勇士",
    "梦幻西游",
    "魔兽世界",
    "moba",
    "第一人称射击",
    "动作角色扮演",
    "大逃杀",
)

_STUDIO_SIGNALS = (
    "游戏",
    "视觉小说",
    "galgame",
    "美少女游戏",
    "制作公司",
    "制作商",
    "开发商",
    "游戏品牌",
    "品牌",
    "社团",
    "会社",
    "软件公司",
)

_FOREIGN_CARD_KEYS = frozenset({"外文名", "日文名", "英文名", "原名", "罗马音", "罗马字"})
_ALIAS_CARD_KEYS = frozenset({"别名"})
_WORK_CARD_KEYS = frozenset({"登场作品", "所属作品", "作品名称", "出自作品", "出自游戏"})


@dataclass(frozen=True)
class BaikeHint:
    """从百度百科公开词条卡片解析出的原名与关联作品线索（仅作跨库桥接提示）。"""

    cn_name: str
    alias_names: tuple[str, ...]
    work_hints: tuple[str, ...]
    description: str


def _clean_baike_value(raw: Any) -> str:
    text = str(raw or "")
    text = _SUP_BLOCK.sub("", text)
    text = _HTML_TAG.sub("", text)
    text = unescape(text)
    return re.sub(r"\s+", " ", text).strip()


def _extract_foreign_aliases(
    foreign_values: list[str], alias_values: list[str], keyword: str
) -> list[str]:
    norm_kw = normalize_for_match(keyword)
    compact_kw = re.sub(r"\s+", "", keyword)
    scored: list[tuple[int, str]] = []
    seen_exact: set[str] = set()

    def _add_candidate(val: str, priority: int, *, allow_han_only: bool) -> None:
        cleaned = _LANG_PREFIX_RE.sub("", val).strip(" \t\r\n-—·・:：")
        if not cleaned or len(cleaned) > 60:
            return
        compact = re.sub(r"\s+", "", cleaned)
        if not compact or compact == compact_kw or compact in seen_exact:
            return
        norm = normalize_for_match(cleaned)
        han, kana, latin = count_script_chars(cleaned)
        if kana == 0 and latin == 0:
            # 仅对外文名/日文名/原名字段保留含日文汉字/空格变体的名称（如「綾地 寧々」「小木曽雪菜」）
            if not (allow_han_only and han > 0):
                return
        if latin > 0 and kana == 0 and han == 0 and len(cleaned) < 2:
            return
        if not allow_han_only and norm == norm_kw:
            return
        seen_exact.add(compact)
        # 优先顺序：含假名 > 含拉丁/罗马音 > 日文汉字变体
        if kana > 0:
            script_rank = 0
        elif latin > 0:
            script_rank = 1
        else:
            script_rank = 1
        scored.append((priority + script_rank, cleaned))

    for values, allow_han, base_prio in (
        (foreign_values, True, 0),
        (alias_values, False, 1),
    ):
        for raw in values:
            cleaned = _clean_baike_value(raw)
            if not cleaned:
                continue
            for segment in _SPLIT_RE.split(cleaned):
                seg = _LANG_PREFIX_RE.sub("", segment).strip()
                if not seg:
                    continue
                # 例如「冬馬 かずさ（とうま かずさ）」-> 优先提取括号前的「冬馬 かずさ」
                outside = _PARENS_RE.sub("", seg).strip()
                inside_matches = _PARENS_RE.findall(seg)
                if outside:
                    _add_candidate(outside, base_prio, allow_han_only=allow_han)
                for inner in inside_matches:
                    # 括号内注音/假名作为次选，避免抢占标准日文原名顺位
                    _add_candidate(inner.strip(), base_prio + 3, allow_han_only=False)

    scored.sort(key=lambda item: item[0])
    return [name for _, name in scored[:4]]


def _extract_work_hints(
    card_work_values: list[str], desc: str, abstract: str
) -> list[str]:
    found: list[str] = []
    seen: set[str] = set()

    def _add_work(title: str) -> None:
        cleaned = _TRAILING_NOTE_RE.sub("", title.strip(" \t\r\n《》「」『』()（）"))
        cleaned = re.sub(r"^(?:游戏|视觉小说|美少女游戏|恋爱冒险游戏|漫画|动画|轻小说)\s*", "", cleaned).strip()
        if not cleaned or len(cleaned) < 2 or len(cleaned) > 60:
            return
        norm = normalize_for_match(cleaned)
        if not norm or norm in seen:
            return
        seen.add(norm)
        found.append(cleaned)

    # 1. 优先从 desc 与登场作品字段中提取《...》书名号作品名
    for text in (*card_work_values, desc, abstract[:160]):
        cleaned_text = _clean_baike_value(text)
        for m in _BOOK_TITLE_RE.findall(cleaned_text):
            _add_work(m)

    # 2. 解析登场作品字段中未带书名号的条目，如「魔女的夜宴(游戏)」「Summer Pockets」「月に寄りそう乙女の作法（近月少女的礼仪）」
    for raw in card_work_values:
        cleaned = _clean_baike_value(raw)
        if not cleaned:
            continue
        for part in _SPLIT_RE.split(cleaned):
            part = part.strip()
            if not part or "《" in part:
                continue
            if any(non_game in part for non_game in ("(漫画", "（漫画", "(动画", "（动画", "(小说", "（小说")):
                continue
            inside = _PARENS_RE.findall(part)
            outside = _PARENS_RE.sub("", part).strip()
            if outside:
                _add_work(outside)
            for inner in inside:
                if inner.strip() not in ("游戏", "漫画", "动画", "小说", "衍生作品"):
                    _add_work(inner.strip())

    return found[:3]


def parse_baike_payload(
    payload: Any, scope: str, keyword: str
) -> Optional[BaikeHint]:
    """解析并按查询维度校验百度百科词条响应，严格过滤非 Galgame 条目。"""
    if not isinstance(payload, dict):
        return None
    title = _clean_baike_value(payload.get("title"))
    if not title:
        return None

    desc = _clean_baike_value(payload.get("desc"))
    abstract = _clean_baike_value(payload.get("abstract"))
    cards = payload.get("card") if isinstance(payload.get("card"), list) else []

    foreign_values: list[str] = []
    alias_values: list[str] = []
    work_values: list[str] = []
    cn_name = ""

    for card in cards:
        if not isinstance(card, dict):
            continue
        cname = str(card.get("name") or "").strip()
        vals = card.get("value") if isinstance(card.get("value"), list) else []
        if cname == "中文名" and vals and not cn_name:
            cn_name = _clean_baike_value(vals[0])
        elif cname in _FOREIGN_CARD_KEYS:
            foreign_values.extend(str(v) for v in vals)
        elif cname in _ALIAS_CARD_KEYS:
            alias_values.extend(str(v) for v in vals)
        elif cname in _WORK_CARD_KEYS:
            work_values.extend(str(v) for v in vals)

    context_text = " ".join(
        (desc, abstract[:220], " ".join(_clean_baike_value(v) for v in work_values))
    ).lower()

    if scope == SCOPE_STUDIO:
        if not any(sig in context_text for sig in _STUDIO_SIGNALS):
            return None
    else:
        has_strong_vn = any(sig in context_text for sig in _STRONG_VN_SIGNALS)
        has_game = has_strong_vn or any(sig in context_text for sig in _GENERAL_GAME_SIGNALS)
        has_non_gal = any(sig in context_text for sig in _NON_GALGAME_SIGNALS)
        if not has_game:
            return None
        if has_non_gal and not has_strong_vn:
            return None
        # 角色模式下，百科条目需明确是虚构角色/人物条目或带有登场作品
        if scope == SCOPE_CHARACTER and not work_values and not any(
            marker in context_text for marker in ("角色", "女主", "男主", "主角", "登场", "配音", "声优")
        ):
            return None

    aliases = _extract_foreign_aliases(foreign_values, alias_values, keyword)
    works = _extract_work_hints(work_values, desc, abstract)
    if not aliases and not works:
        return None

    return BaikeHint(
        cn_name=cn_name or (title if has_chinese_chars(title) else ""),
        alias_names=tuple(aliases),
        work_hints=tuple(works),
        description=abstract,
    )


class BaikeHintClient:
    """国内可直连的百度百科公开词条卡片客户端，用于中文角色/社团名到日文原名与作品名的确定性桥接。"""

    def __init__(self, settings: Settings):
        self._settings = settings

    def _timeout(self) -> aiohttp.ClientTimeout:
        total = min(self._settings.request_timeout, 8)
        return aiohttp.ClientTimeout(total=total, sock_connect=min(total, 5))

    def _proxy(self) -> Optional[str]:
        return self._settings.proxy or None

    async def resolve(
        self, session: aiohttp.ClientSession, scope: str, keyword: str
    ) -> Optional[BaikeHint]:
        trimmed = keyword.strip()
        if not trimmed or not has_chinese_chars(trimmed):
            return None
        params = {
            "scope": "103",
            "format": "json",
            "appid": "379020",
            "bk_key": trimmed,
            "bk_length": "600",
        }
        headers = {
            "User-Agent": _USER_AGENT,
            "Accept": "application/json, text/plain, */*",
            "Accept-Language": "zh-CN,zh;q=0.9",
            "Referer": "https://baike.baidu.com/",
        }
        payload: Any = None
        for attempt in range(3):
            try:
                async with session.get(
                    BAIKE_API_URL,
                    params=params,
                    headers=headers,
                    proxy=self._proxy(),
                    timeout=self._timeout(),
                ) as resp:
                    if resp.status != 200:
                        raise SourceError(f"百科提示接口返回 HTTP {resp.status}")
                    payload = await resp.json(content_type=None)
            except SourceError:
                raise
            except (aiohttp.ClientError, asyncio.TimeoutError, ValueError) as exc:
                raise SourceError(f"百科提示接口请求异常：{exc}") from exc

            # 百度百科公开卡片偶发返回 {"errno": 2} 瞬时错误，短暂退避重试即可稳定获取；不存在词条返回 {} 直接结束
            if isinstance(payload, dict) and payload.get("errno"):
                if attempt < 2:
                    await asyncio.sleep(0.25 * (attempt + 1))
                    continue
                return None
            break

        return parse_baike_payload(payload, scope, trimmed)
