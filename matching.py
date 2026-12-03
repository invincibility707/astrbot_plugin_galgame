from __future__ import annotations

import re
from difflib import SequenceMatcher
from typing import Iterable

from .models import (
    SCOPE_AUTO,
    SCOPE_CHARACTER,
    SCOPE_STUDIO,
    SCOPE_WORK,
    ParsedQuery,
)
from .text_utils import normalize_for_match

_PREFIX_MAP = {
    # 作品
    "作品": SCOPE_WORK,
    "游戏": SCOPE_WORK,
    "gal": SCOPE_WORK,
    "work": SCOPE_WORK,
    "game": SCOPE_WORK,
    "vn": SCOPE_WORK,
    # 角色
    "角色": SCOPE_CHARACTER,
    "人物": SCOPE_CHARACTER,
    "女主": SCOPE_CHARACTER,
    "男主": SCOPE_CHARACTER,
    "char": SCOPE_CHARACTER,
    "character": SCOPE_CHARACTER,
    # 会社 / 社团
    "会社": SCOPE_STUDIO,
    "社团": SCOPE_STUDIO,
    "制作会社": SCOPE_STUDIO,
    "制作社团": SCOPE_STUDIO,
    "制作商": SCOPE_STUDIO,
    "厂商": SCOPE_STUDIO,
    "开发商": SCOPE_STUDIO,
    "公司": SCOPE_STUDIO,
    "品牌": SCOPE_STUDIO,
    "studio": SCOPE_STUDIO,
    "producer": SCOPE_STUDIO,
    "dev": SCOPE_STUDIO,
    "org": SCOPE_STUDIO,
}

_COLON_SPLIT = re.compile(r"^([^\s:：]+)\s*[:：]\s*(.+)$")


def parse_gal_command(raw_body: str) -> ParsedQuery:
    """解析 /gal 后的参数，支持可选显式范围前缀与默认自动识别。"""
    text = raw_body.strip()
    if not text:
        return ParsedQuery(scope=SCOPE_AUTO, keyword="")

    colon_match = _COLON_SPLIT.match(text)
    if colon_match:
        prefix = colon_match.group(1).strip().lower()
        rest = colon_match.group(2).strip()
        if prefix in _PREFIX_MAP and rest:
            return ParsedQuery(scope=_PREFIX_MAP[prefix], keyword=rest)

    parts = text.split(maxsplit=1)
    if len(parts) == 2:
        prefix = parts[0].strip().lower()
        rest = parts[1].strip()
        if prefix in _PREFIX_MAP and rest:
            return ParsedQuery(scope=_PREFIX_MAP[prefix], keyword=rest)

    return ParsedQuery(scope=SCOPE_AUTO, keyword=text)


def _bigrams(text: str) -> set[str]:
    if len(text) < 2:
        return {text} if text else set()
    return {text[i : i + 2] for i in range(len(text) - 1)}


def _pair_score(nq: str, nc: str) -> float:
    if not nq or not nc:
        return 0.0
    if nq == nc:
        return 1.0

    shorter, longer = (nq, nc) if len(nq) <= len(nc) else (nc, nq)
    len_ratio = len(shorter) / len(longer)

    if nc.startswith(nq) or nq.startswith(nc):
        return 0.86 + 0.12 * len_ratio

    # 日系角色名常以名字结尾（如「在原七海」「小木曾雪菜」「有坂真白」），后缀命中与前缀同等权重
    if len(shorter) >= 2 and (nc.endswith(nq) or nq.endswith(nc)):
        return 0.86 + 0.12 * len_ratio

    if nq in nc or nc in nq:
        # 避免极短单字误判为高分命中
        if len(shorter) == 1 and len(longer) >= 4:
            return 0.45 + 0.20 * len_ratio
        return 0.78 + 0.14 * len_ratio

    seq_ratio = SequenceMatcher(None, nq, nc).ratio()

    qb = _bigrams(nq)
    cb = _bigrams(nc)
    if qb and cb:
        jaccard = len(qb & cb) / len(qb | cb)
        containment = len(qb & cb) / min(len(qb), len(cb))
        ngram_score = 0.65 * jaccard + 0.35 * containment
    else:
        ngram_score = 0.0

    return max(seq_ratio, ngram_score * 0.90)


def fuzzy_score(query: str, candidates: Iterable[str]) -> float:
    """计算查询词与一组候选名称之间的最高模糊匹配分（0.0 ~ 1.0）。"""
    nq = normalize_for_match(query)
    if not nq:
        return 0.0
    best = 0.0
    for candidate in candidates:
        nc = normalize_for_match(candidate)
        if not nc:
            continue
        score = _pair_score(nq, nc)
        if score > best:
            best = score
            if best >= 1.0:
                return 1.0
    return best
