from __future__ import annotations

import asyncio
import math
from dataclasses import dataclass, replace
from time import monotonic
from typing import Any, Awaitable, Callable, Optional

import aiohttp
from astrbot.api import logger

from .baike_client import BaikeHintClient
from .bangumi_client import (
    BGM_SOURCE_NAME,
    BGM_WEB_BASE,
    BangumiClient,
    BgmCharacterHit,
    BgmPersonHit,
    BgmSubjectHit,
    _extract_image,
    _extract_infobox_values,
)
from .cache import ImageCache, TTLCache
from .matching import fuzzy_score
from .models import (
    MATCH_CHARACTER_PROFILE,
    MATCH_STUDIO_LIST,
    MATCH_WORK,
    SCOPE_AUTO,
    SCOPE_CHARACTER,
    SCOPE_STUDIO,
    SCOPE_WORK,
    CharacterAppearance,
    CharacterProfile,
    GalgameCharacter,
    GalgameWork,
    LookupResult,
    ParsedQuery,
    SourceError,
    StudioInfo,
)
from .settings import Settings
from .text_utils import (
    clean_plain_text,
    has_chinese_chars,
    needs_chinese_translation,
    normalize_for_match,
)
from .vndb_client import (
    VndbCharacterHit,
    VndbClient,
    VndbProducerHit,
    VndbVnHit,
    _pick_titles,
)
from .ymgal_client import YMGAL_BASE, YMGAL_SOURCE_NAME, YmgalClient, YmgalSearchHit

AliasResolver = Callable[[str, str], Awaitable[tuple[list[str], list[str]]]]

_COOLDOWN_SECONDS = 300.0
_MIN_MATCH_SCORE = 0.42
_MAX_IMAGE_BYTES = 10 * 1024 * 1024
_IMAGE_MAGIC_PREFIXES = (
    b"\xff\xd8\xff",  # JPEG
    b"\x89PNG\r\n\x1a\n",  # PNG
    b"GIF87a",
    b"GIF89a",
    b"RIFF",  # WEBP
)
_USER_AGENT = "invincibility707/astrbot_plugin_galgame"


@dataclass(frozen=True)
class _Candidate:
    dimension: str  # work | character | studio
    source: str  # ymgal | bangumi | vndb
    score: float
    popularity: float
    payload: Any
    matched_label: str = ""
    via_llm: bool = False
    work_verified: bool = False


def _is_valid_image_bytes(content_type: str, data: bytes) -> bool:
    if not data or len(data) < 16 or len(data) > _MAX_IMAGE_BYTES:
        return False
    ct = content_type.lower()
    if ct.startswith("image/"):
        return True
    return any(data.startswith(sig) for sig in _IMAGE_MAGIC_PREFIXES)


def _supplement_missing_characters(
    base: GalgameWork, extra: GalgameWork, max_characters: int
) -> GalgameWork:
    """当主来源角色过少（<=1）时，从备用来源按归一化名称去重补足缺失的主要角色。"""
    if max_characters <= 0 or not extra.characters:
        return base
    seen_keys: set[str] = set()
    merged: list[GalgameCharacter] = list(base.characters)
    for ch in merged:
        for alias in (ch.name, ch.original_name):
            key = normalize_for_match(alias)
            if key:
                seen_keys.add(key)

    added = False
    for ch in extra.characters:
        if len(merged) >= max_characters:
            break
        keys = [
            k
            for k in (normalize_for_match(ch.name), normalize_for_match(ch.original_name))
            if k
        ]
        if any(k in seen_keys for k in keys):
            continue
        merged.append(ch)
        seen_keys.update(keys)
        added = True

    if not added:
        return base

    return replace(
        base,
        characters=tuple(merged[:max_characters]),
        sources=tuple(dict.fromkeys((*base.sources, *extra.sources))),
        source_urls=tuple(dict.fromkeys((*base.source_urls, *extra.source_urls))),
    )


def _merge_work_chinese(base: GalgameWork, cn: GalgameWork) -> GalgameWork:
    """将中文来源（月幕 / Bangumi）的数据融合进基础作品（如 VNDB），优先保留中文简介与角色信息。"""
    title = cn.title if has_chinese_chars(cn.title) else (base.title or cn.title)
    original_title = base.original_title or cn.original_title
    developer = cn.developer if has_chinese_chars(cn.developer) else (base.developer or cn.developer)
    developer_orig = base.developer_original or cn.developer_original

    if cn.summary and (not base.summary or needs_chinese_translation(base.summary)):
        summary = cn.summary
    else:
        summary = base.summary or cn.summary

    # 按归一化角色名合并角色中文名、简介与 CV，同时保留基础来源（VNDB）的 NSFW 标记
    cn_char_index: dict[str, GalgameCharacter] = {}
    for ch in cn.characters:
        for alias in (ch.original_name, ch.name):
            key = normalize_for_match(alias)
            if key and key not in cn_char_index:
                cn_char_index[key] = ch

    merged_chars: list[GalgameCharacter] = []
    if base.characters:
        for ch in base.characters:
            matched_cn: Optional[GalgameCharacter] = None
            for alias in (ch.name, ch.original_name):
                key = normalize_for_match(alias)
                if key and key in cn_char_index:
                    matched_cn = cn_char_index[key]
                    break
            if matched_cn is not None:
                c_name = (
                    matched_cn.name
                    if has_chinese_chars(matched_cn.name)
                    else ch.name
                )
                c_orig = ch.original_name or matched_cn.original_name
                if normalize_for_match(c_orig) == normalize_for_match(c_name):
                    c_orig = ""
                c_desc = (
                    matched_cn.description
                    if matched_cn.description
                    and (not ch.description or needs_chinese_translation(ch.description))
                    else (ch.description or matched_cn.description)
                )
                merged_chars.append(
                    replace(
                        ch,
                        name=c_name,
                        original_name=c_orig,
                        cv=ch.cv or matched_cn.cv,
                        description=c_desc,
                        image_url=ch.image_url or matched_cn.image_url,
                        is_nsfw_image=ch.is_nsfw_image or matched_cn.is_nsfw_image,
                    )
                )
            else:
                merged_chars.append(ch)
    else:
        merged_chars = list(cn.characters)

    sources = tuple(dict.fromkeys((*cn.sources, *base.sources)))
    source_urls = tuple(dict.fromkeys((*cn.source_urls, *base.source_urls)))
    tags = cn.tags if (cn.tags and has_chinese_chars(" ".join(cn.tags))) else (base.tags or cn.tags)

    return GalgameWork(
        title=title,
        original_title=original_title,
        aliases=tuple(dict.fromkeys((*base.aliases, *cn.aliases))),
        developer=developer,
        developer_original=developer_orig,
        release_date=base.release_date or cn.release_date,
        rating=base.rating if base.rating is not None else cn.rating,
        vote_count=base.vote_count or cn.vote_count,
        tags=tags,
        summary=summary,
        cover_url=base.cover_url or cn.cover_url,
        cover_is_nsfw=base.cover_is_nsfw or cn.cover_is_nsfw,
        characters=tuple(merged_chars),
        sources=sources,
        source_urls=source_urls,
        restricted=base.restricted if base.restricted is not None else cn.restricted,
    )


class GalgameAggregator:
    """聚合月幕 Galgame、Bangumi 与 VNDB 的异步查询与图片下载服务。"""

    def __init__(self, settings: Settings):
        self.settings = settings
        self.ymgal = YmgalClient(settings)
        self.bangumi = BangumiClient(settings)
        self.vndb = VndbClient(settings)
        self.baike = BaikeHintClient(settings)

        self._session: Optional[aiohttp.ClientSession] = None
        self._source_cooldown_until: dict[str, float] = {}
        self._query_cache: TTLCache[Optional[LookupResult]] = TTLCache(
            ttl_seconds=settings.query_ttl_minutes * 60.0,
            max_entries=128,
        )
        self._image_cache = ImageCache(
            ttl_seconds=settings.image_ttl_minutes * 60.0,
            max_entries=settings.image_max_entries,
            max_bytes=settings.image_max_mib * 1024 * 1024,
        )

    async def _get_session(self) -> aiohttp.ClientSession:
        if self._session is None or self._session.closed:
            connector = aiohttp.TCPConnector(limit=16, ttl_dns_cache=300)
            self._session = aiohttp.ClientSession(connector=connector)
        return self._session

    async def close(self) -> None:
        self._query_cache.clear()
        self._image_cache.clear()
        self._source_cooldown_until.clear()
        session, self._session = self._session, None
        if session is not None and not session.closed:
            await session.close()

    def _enabled_sources(self) -> tuple[str, ...]:
        if self.settings.source_strategy == "auto":
            return ("ymgal", "bangumi", "vndb")
        return (self.settings.source_strategy,)

    def _is_multi_source(self) -> bool:
        return self.settings.source_strategy == "auto"

    def _in_cooldown(self, source: str) -> bool:
        if source != "baike" and not self._is_multi_source():
            return False
        until = self._source_cooldown_until.get(source, 0.0)
        return monotonic() < until

    def _mark_failed(self, source: str) -> None:
        if source == "baike" or self._is_multi_source():
            self._source_cooldown_until[source] = monotonic() + _COOLDOWN_SECONDS

    def _mark_ok(self, source: str) -> None:
        self._source_cooldown_until.pop(source, None)

    def _cache_key(self, parsed: ParsedQuery) -> str:
        return "|".join(
            (
                self.settings.source_strategy,
                self.settings.studio_work_sort,
                str(self.settings.studio_max_works),
                str(self.settings.character_max_results),
                str(self.settings.character_max_works),
                "1" if self.settings.main_characters_only else "0",
                str(self.settings.max_characters),
                "1" if self.settings.hide_spoilers else "0",
                parsed.scope,
                normalize_for_match(parsed.keyword),
            )
        )

    async def lookup(
        self,
        parsed: ParsedQuery,
        *,
        alias_resolver: Optional[AliasResolver] = None,
    ) -> Optional[LookupResult]:
        keyword = parsed.keyword.strip()
        if not keyword:
            return None

        cache_key = self._cache_key(parsed)
        cached = self._query_cache.get(cache_key)
        if cached is not None:
            return cached

        session = await self._get_session()
        sources = self._enabled_sources()

        candidates: list[_Candidate] = []
        errors: list[tuple[str, SourceError]] = []

        tasks: list[tuple[str, Any]] = []
        want_work = parsed.scope in (SCOPE_AUTO, SCOPE_WORK)
        want_char = parsed.scope in (SCOPE_AUTO, SCOPE_CHARACTER)
        want_studio = parsed.scope in (SCOPE_AUTO, SCOPE_STUDIO)

        if "ymgal" in sources and not self._in_cooldown("ymgal"):
            if want_work or (want_studio and not self._is_multi_source()):
                tasks.append(
                    ("ymgal", self._search_ymgal_candidates(session, keyword, want_work, want_studio))
                )
        if "bangumi" in sources and not self._in_cooldown("bangumi"):
            tasks.append(
                (
                    "bangumi",
                    self._search_bangumi_candidates(
                        session, keyword, want_work, want_char, want_studio
                    ),
                )
            )
        if "vndb" in sources and not self._in_cooldown("vndb"):
            tasks.append(
                (
                    "vndb",
                    self._search_vndb_candidates(
                        session, keyword, want_work, want_char, want_studio
                    ),
                )
            )

        # 若在多源模式下全部处于冷却期，强制重置冷却重试一次
        if not tasks and self._is_multi_source():
            self._source_cooldown_until.clear()
            tasks = [
                ("ymgal", self._search_ymgal_candidates(session, keyword, want_work, want_studio)),
                (
                    "bangumi",
                    self._search_bangumi_candidates(
                        session, keyword, want_work, want_char, want_studio
                    ),
                ),
                (
                    "vndb",
                    self._search_vndb_candidates(
                        session, keyword, want_work, want_char, want_studio
                    ),
                ),
            ]

        raw_outcomes = await asyncio.gather(
            *(coro for _, coro in tasks), return_exceptions=True
        )
        for (src, _), outcome in zip(tasks, raw_outcomes):
            if isinstance(outcome, SourceError):
                self._mark_failed(src)
                errors.append((src, outcome))
                logger.warning(
                    f"Galgame盒子数据源 {src} 请求失败（冷却 {int(_COOLDOWN_SECONDS)}s）：{outcome}"
                )
            elif isinstance(outcome, Exception):
                self._mark_failed(src)
                errors.append((src, SourceError(str(outcome))))
                logger.warning(
                    f"Galgame盒子数据源 {src} 请求异常（冷却 {int(_COOLDOWN_SECONDS)}s）：{outcome}"
                )
            else:
                self._mark_ok(src)
                candidates.extend(outcome)

        # 当中文查询未命中高置信度热门候选（例如国内服务器 Bangumi 超时，VNDB 对片假名角色「丛雨/ムラサメ」无法直搜中文名），
        # 先使用国内直连的百科词条桥接获取确定性原名与作品线索，必要时再触发大模型联想并回查真实数据库校验。
        if self._needs_alias_expansion(parsed.scope, keyword, candidates):
            expanded = await self._expand_candidates(
                session, parsed.scope, keyword, sources, alias_resolver
            )
            candidates.extend(expanded)

        if not candidates:
            if errors and len(errors) == len(tasks):
                detail = "；".join(f"{src}: {err}" for src, err in errors)
                raise SourceError(detail)
            return None

        ordered_candidates = self._rank_candidates(candidates, parsed.scope)
        if not ordered_candidates:
            return None

        result: Optional[LookupResult] = None
        chosen_cand: Optional[_Candidate] = None
        if parsed.scope == SCOPE_CHARACTER:
            result, chosen_cand = await self._resolve_character_candidates(
                session, ordered_candidates, keyword=keyword
            )
        else:
            for cand in ordered_candidates[:8]:
                result = await self._resolve_candidate(session, cand, keyword=keyword)
                if result is not None:
                    chosen_cand = cand
                    break

        if result is not None and chosen_cand is not None:
            # 若存在上游数据源报错且当前仅为低置信度/未校验回退结果，则不写入长缓存，避免污染后续重试
            is_degraded = bool(errors) and (
                (chosen_cand.score < 0.95 and chosen_cand.popularity < 30.0)
                or (chosen_cand.via_llm and not chosen_cand.work_verified)
            )
            if not is_degraded:
                self._query_cache.set(cache_key, result)
        return result

    @staticmethod
    def _candidate_identity(cand: _Candidate) -> tuple[str, str]:
        if cand.source == "vndb" and isinstance(cand.payload, VndbCharacterHit):
            return ("vndb", cand.payload.char_id)
        if cand.source == "bangumi" and isinstance(cand.payload, BgmCharacterHit):
            return ("bangumi", str(cand.payload.character_id))
        if cand.source == "ymgal" and isinstance(cand.payload, tuple) and cand.payload:
            return ("ymgal", str(cand.payload[0]))
        return (cand.source, normalize_for_match(cand.matched_label))

    @staticmethod
    def _should_include_extra_character(primary: _Candidate, cand: _Candidate) -> bool:
        """判断次优角色候选是否具备足够的相关度与热度，值得与首位合并为多角色聊天记录。"""
        if cand.score < 0.78 or cand.score < primary.score - 0.18:
            return False
        if cand.via_llm and not cand.work_verified:
            return False

        def _is_obscure(c: _Candidate) -> bool:
            if c.source == "bangumi":
                return c.popularity < 15.0
            if c.source == "vndb":
                return c.popularity < 50.0
            return False

        def _is_dominant(c: _Candidate) -> bool:
            if c.score < 0.98:
                return False
            if c.work_verified:
                return True
            if c.source == "bangumi":
                return c.popularity >= 80.0
            if c.source == "vndb":
                return c.popularity >= 200.0
            return c.popularity >= 100.0

        # 若首位是压倒性热门精确命中（如「丛雨」-> 千恋万花），过滤冷门前缀杂项（如 3 票「叢雨 あゆ」）
        if _is_dominant(primary):
            if _is_obscure(cand):
                return False
            if cand.source == primary.source:
                ratio = 0.05 if cand.source == "bangumi" else 0.02
                if cand.popularity < primary.popularity * ratio:
                    return False
            return cand.score >= 0.82

        # 首位为常见名/部分匹配（如「七海」「雪菜」「真白」）时，保留同样具备热度的多角色
        if not _is_obscure(primary) and _is_obscure(cand):
            return False
        return True

    @staticmethod
    def _is_same_character_profile(a: CharacterProfile, b: CharacterProfile) -> bool:
        """跨源角色去重：相同来源链接，或归一化角色名一致且关联作品重合/全名一致。"""
        urls_a = {u for _, u in a.source_urls if u}
        urls_b = {u for _, u in b.source_urls if u}
        if urls_a and urls_b and (urls_a & urls_b):
            return True

        names_a = {
            normalize_for_match(n) for n in (a.name, a.original_name) if n
        } - {""}
        names_b = {
            normalize_for_match(n) for n in (b.name, b.original_name) if n
        } - {""}
        shared_names = names_a & names_b
        if not shared_names:
            return False

        titles_a = [
            t for app in a.appearances for t in (app.title, app.original_title) if t
        ]
        titles_b = [
            t for app in b.appearances for t in (app.title, app.original_title) if t
        ]
        if titles_a and titles_b:
            for ta in titles_a:
                if fuzzy_score(ta, titles_b) >= 0.80:
                    return True

        return any(len(n) >= 4 for n in shared_names)

    async def _resolve_character_candidates(
        self,
        session: aiohttp.ClientSession,
        ordered_candidates: list[_Candidate],
        *,
        keyword: str,
    ) -> tuple[Optional[LookupResult], Optional[_Candidate]]:
        """解析角色候选：按智能去噪规则收集 1..character_max_results 位去重后的 Galgame 角色。"""
        max_results = self.settings.character_max_results
        deduped_cands: list[_Candidate] = []
        seen_ids: set[tuple[str, str]] = set()
        for cand in ordered_candidates:
            if cand.dimension != SCOPE_CHARACTER:
                continue
            cid = self._candidate_identity(cand)
            if cid in seen_ids:
                continue
            seen_ids.add(cid)
            deduped_cands.append(cand)

        if not deduped_cands:
            return None, None

        # 1. 先顺序找到第一位合法的 Galgame 角色作为锚点（跳过非游戏角色或被拦截的幻觉候选）
        primary_cand: Optional[_Candidate] = None
        primary_profile: Optional[CharacterProfile] = None
        primary_idx = -1
        for idx, cand in enumerate(deduped_cands[:10]):
            res = await self._resolve_character_candidate(session, cand, keyword=keyword)
            if res is not None and res.character is not None:
                primary_cand = cand
                primary_profile = res.character
                primary_idx = idx
                break

        if primary_cand is None or primary_profile is None:
            return None, None

        profiles: list[CharacterProfile] = [primary_profile]

        # 2. 若允许返回多位角色，筛选通过智能相关度与热度门限的次优候选并受控并发解析、跨源去重
        if max_results > 1:
            extra_pool = [
                cand
                for cand in deduped_cands[primary_idx + 1 :]
                if self._should_include_extra_character(primary_cand, cand)
            ][: min(max_results * 2 + 2, 12)]

            if extra_pool:
                sem = asyncio.Semaphore(3)

                async def _load_extra(c: _Candidate) -> Optional[CharacterProfile]:
                    async with sem:
                        try:
                            res = await self._resolve_character_candidate(
                                session, c, keyword=keyword
                            )
                        except SourceError:
                            return None
                        return res.character if res is not None else None

                resolved_extras = await asyncio.gather(
                    *(_load_extra(c) for c in extra_pool)
                )
                for prof in resolved_extras:
                    if prof is None:
                        continue
                    if any(self._is_same_character_profile(existing, prof) for existing in profiles):
                        continue
                    profiles.append(prof)
                    if len(profiles) >= max_results:
                        break

        result = LookupResult(
            match_type=MATCH_CHARACTER_PROFILE,
            matched_label=profiles[0].name,
            character=profiles[0],
            characters=tuple(profiles),
        )
        return result, primary_cand

    @staticmethod
    def _needs_alias_expansion(
        scope: str, keyword: str, candidates: list[_Candidate]
    ) -> bool:
        if not has_chinese_chars(keyword):
            return False
        scoped = (
            candidates
            if scope == SCOPE_AUTO
            else [c for c in candidates if c.dimension == scope]
        )
        if not scoped:
            return True
        if scope == SCOPE_CHARACTER:
            best = max(scoped, key=lambda c: (round(c.score, 4), c.popularity))
            # 非精确命中（如前缀误命中「叢雨 あゆ」）或极冷门条目（评分/收藏 < 30）时触发原名联想校验
            return best.score < 0.99 or best.popularity < 30.0
        best = max(scoped, key=lambda c: (round(c.score, 4), c.popularity))
        return best.score < 0.78

    async def _search_vndb_with_hints(
        self,
        session: aiohttp.ClientSession,
        scope: str,
        keyword: str,
        alias_names: list[str] | tuple[str, ...],
        work_hints: list[str] | tuple[str, ...],
        *,
        via_llm: bool,
    ) -> list[_Candidate]:
        """根据百科桥接或大模型给出的外文原名与作品线索回查 VNDB，并进行作品一致性校验。"""
        norm_kw = normalize_for_match(keyword)
        clean_aliases = [
            a.strip()
            for a in dict.fromkeys(alias_names)
            if a and a.strip() and normalize_for_match(a) != norm_kw
        ][:3]
        clean_works = [w.strip() for w in dict.fromkeys(work_hints) if w and w.strip()][:3]
        if not clean_aliases:
            return []

        found: list[_Candidate] = []
        for alias in clean_aliases:
            try:
                if scope == SCOPE_CHARACTER:
                    hits = await self.vndb.search_characters(session, alias, limit=12)
                    for hit in hits:
                        if not hit.vns:
                            continue
                        sim = fuzzy_score(alias, (hit.original_name, hit.name, *hit.aliases))
                        if sim < 0.78:
                            continue
                        work_matched = False
                        if clean_works:
                            for vn in hit.vns:
                                t_pref, t_orig, t_aliases = _pick_titles(vn)
                                all_vn_names = (t_pref, t_orig, *t_aliases)
                                if any(
                                    fuzzy_score(wh, all_vn_names) >= 0.78
                                    for wh in clean_works
                                ):
                                    work_matched = True
                                    break
                        if work_matched:
                            final_score = min(1.0, sim + 0.03)
                        elif clean_works:
                            # 给出了明确作品线索但该角色不在对应作品中（防止同名/幻觉片假名串台，如「ムラサキ/村崎」）
                            final_score = min(sim * 0.82, 0.84)
                        elif via_llm:
                            final_score = min(sim * 0.90, 0.90)
                        else:
                            final_score = min(sim, 0.96)
                        max_votes = max(
                            (int(v.get("votecount") or 0) for v in hit.vns), default=0
                        )
                        found.append(
                            _Candidate(
                                dimension=SCOPE_CHARACTER,
                                source="vndb",
                                score=final_score,
                                popularity=float(max_votes),
                                payload=hit,
                                matched_label=hit.original_name or hit.name,
                                via_llm=via_llm,
                                work_verified=work_matched,
                            )
                        )
                elif scope == SCOPE_WORK:
                    hits_vn = await self.vndb.search_vns(session, alias, limit=5)
                    for hit_vn in hits_vn:
                        sim = fuzzy_score(
                            alias, (hit_vn.title, hit_vn.original_title, *hit_vn.aliases)
                        )
                        if sim >= 0.78:
                            found.append(
                                _Candidate(
                                    dimension=SCOPE_WORK,
                                    source="vndb",
                                    score=min(sim, 0.94) if via_llm else sim,
                                    popularity=float(hit_vn.vote_count),
                                    payload=hit_vn,
                                    matched_label=hit_vn.title,
                                    via_llm=via_llm,
                                    work_verified=not via_llm,
                                )
                            )
                elif scope == SCOPE_STUDIO:
                    hits_p = await self.vndb.search_producers(session, alias, limit=5)
                    for idx, hit_p in enumerate(hits_p):
                        sim = fuzzy_score(
                            alias, (hit_p.name, hit_p.original_name, *hit_p.aliases)
                        )
                        if sim >= 0.78:
                            found.append(
                                _Candidate(
                                    dimension=SCOPE_STUDIO,
                                    source="vndb",
                                    score=min(sim, 0.94) if via_llm else sim,
                                    popularity=200.0 - idx * 20.0,
                                    payload=hit_p,
                                    matched_label=hit_p.original_name or hit_p.name,
                                    via_llm=via_llm,
                                    work_verified=not via_llm,
                                )
                            )
            except SourceError:
                self._mark_failed("vndb")
                break
        return found

    async def _expand_candidates(
        self,
        session: aiohttp.ClientSession,
        scope: str,
        keyword: str,
        sources: tuple[str, ...],
        alias_resolver: Optional[AliasResolver],
    ) -> list[_Candidate]:
        extra_candidates: list[_Candidate] = []
        collected_works: list[str] = []
        collected_aliases: list[str] = []

        # 第一阶段：优先通过国内直连的百科词条卡片做确定性跨语种桥接（零限流、无大模型幻觉）
        if not self._in_cooldown("baike"):
            try:
                hint = await self.baike.resolve(session, scope, keyword)
                self._mark_ok("baike")
            except SourceError as exc:
                self._mark_failed("baike")
                logger.warning(f"Galgame盒子百科桥接失败（冷却 {int(_COOLDOWN_SECONDS)}s）：{exc}")
                hint = None
            if hint is not None:
                logger.info(
                    f"Galgame盒子百科桥接({scope}:{keyword}) -> "
                    f"names={list(hint.alias_names)}, works={list(hint.work_hints)}"
                )
                collected_aliases.extend(hint.alias_names)
                collected_works.extend(hint.work_hints)
                if hint.alias_names and "vndb" in sources and not self._in_cooldown("vndb"):
                    extra_candidates.extend(
                        await self._search_vndb_with_hints(
                            session,
                            scope,
                            keyword,
                            hint.alias_names,
                            hint.work_hints,
                            via_llm=False,
                        )
                    )
                if (
                    scope == SCOPE_CHARACTER
                    and "ymgal" in sources
                    and not self._in_cooldown("ymgal")
                    and hint.work_hints
                    and not any(
                        c.work_verified and c.score >= 0.95 and c.popularity >= 30.0
                        for c in extra_candidates
                    )
                ):
                    ym_cands = await self._search_ymgal_character_candidates(
                        session,
                        hint.work_hints,
                        (keyword, *hint.alias_names),
                    )
                    extra_candidates.extend(ym_cands)

        # 判断确定性百科桥接是否已给出高置信度且经校验的命中；若已命中则跳过大模型调用
        has_strong_deterministic_hit = (
            any(
                c.score >= 0.95 and (c.work_verified or c.popularity >= 100.0)
                for c in extra_candidates
            )
            if scope == SCOPE_CHARACTER
            else any(c.score >= 0.85 for c in extra_candidates)
        )

        # 第二阶段：仅当百科未覆盖（如社区外号「幼刀」「萝卜子」「罚抄」）时调用大模型联想并严格回查校验
        if not has_strong_deterministic_hit and alias_resolver is not None:
            try:
                alias_names, work_hints = await alias_resolver(scope, keyword)
            except Exception:
                alias_names, work_hints = [], []

            if alias_names or work_hints:
                logger.info(
                    f"Galgame盒子 LLM 别名扩展({scope}:{keyword}) -> "
                    f"names={alias_names}, works={work_hints}"
                )
                collected_aliases.extend(alias_names)
                collected_works.extend(work_hints)
                if alias_names and "vndb" in sources and not self._in_cooldown("vndb"):
                    extra_candidates.extend(
                        await self._search_vndb_with_hints(
                            session,
                            scope,
                            keyword,
                            alias_names,
                            work_hints,
                            via_llm=True,
                        )
                    )
                if (
                    scope == SCOPE_CHARACTER
                    and "ymgal" in sources
                    and not self._in_cooldown("ymgal")
                    and work_hints
                    and not any(
                        c.work_verified and c.score >= 0.95 and c.popularity >= 30.0
                        for c in extra_candidates
                    )
                ):
                    ym_cands = await self._search_ymgal_character_candidates(
                        session,
                        tuple(work_hints),
                        (keyword, *alias_names),
                    )
                    extra_candidates.extend(ym_cands)

        # 第三阶段：若仍无高置信度角色命中且月幕可用，尝试直接用关键词在月幕做反向角色检索
        if (
            scope == SCOPE_CHARACTER
            and "ymgal" in sources
            and not self._in_cooldown("ymgal")
            and not any(
                c.work_verified or (c.score >= 0.95 and c.popularity >= 30.0)
                for c in extra_candidates
            )
        ):
            ym_query_terms = tuple(dict.fromkeys((*collected_works[:2], keyword)))
            match_targets = tuple(dict.fromkeys((keyword, *collected_aliases[:4])))
            ym_cands = await self._search_ymgal_character_candidates(
                session, ym_query_terms, match_targets
            )
            extra_candidates.extend(ym_cands)

        return extra_candidates

    async def _search_ymgal_character_candidates(
        self,
        session: aiohttp.ClientSession,
        game_queries: tuple[str, ...] | list[str],
        char_targets: tuple[str, ...],
    ) -> list[_Candidate]:
        """利用月幕游戏检索 + 游戏详情中的角色映射反向查找中文角色。"""
        found: list[_Candidate] = []
        seen_gids: set[int] = set()

        for game_query in game_queries[:2]:
            q = game_query.strip()
            if not q:
                continue
            try:
                game_hits = await self.ymgal.search_games(session, q, limit=3)
            except SourceError:
                self._mark_failed("ymgal")
                return found

            for g_hit in game_hits[:2]:
                if g_hit.gid in seen_gids:
                    continue
                seen_gids.add(g_hit.gid)
                try:
                    raw = await self.ymgal.get_game_raw(session, g_hit.gid)
                except SourceError:
                    self._mark_failed("ymgal")
                    return found
                if not raw:
                    continue
                self._mark_ok("ymgal")
                game = raw["game"]
                cid_mapping = raw.get("cidMapping") if isinstance(raw.get("cidMapping"), dict) else {}
                pid_mapping = raw.get("pidMapping") if isinstance(raw.get("pidMapping"), dict) else {}
                raw_rels = game.get("characters") if isinstance(game.get("characters"), list) else []

                # 按主角(1) -> 主要女主(2) -> 其他角色排序并去重 cid
                ordered_rels: list[tuple[int, int, dict[str, Any]]] = []
                seen_cids: set[int] = set()
                for rel in raw_rels:
                    if not isinstance(rel, dict):
                        continue
                    cid = YmgalClient._parse_int(rel.get("cid"))
                    if cid is None or cid in seen_cids:
                        continue
                    seen_cids.add(cid)
                    pos = YmgalClient._parse_int(rel.get("characterPosition"))
                    pos_rank = 0 if pos == 1 else (1 if pos == 2 else 2)
                    ordered_rels.append((pos_rank, cid, rel))
                ordered_rels.sort(key=lambda item: item[0])

                def _build_ym_cand(
                    cid: int,
                    rel: dict[str, Any],
                    detail: Optional[dict[str, Any]],
                    base_entry: Any,
                    sim: float,
                ) -> _Candidate:
                    cv_id = YmgalClient._parse_int(rel.get("cvId"))
                    cv_entry = (
                        (pid_mapping.get(str(cv_id)) or pid_mapping.get(cv_id))
                        if cv_id is not None
                        else None
                    )
                    cv_name = (
                        str(cv_entry.get("name") or "").strip()
                        if isinstance(cv_entry, dict)
                        else ""
                    )
                    pos = YmgalClient._parse_int(rel.get("characterPosition"))
                    role = "主角" if pos == 1 else "主要角色"
                    base_name = (
                        str(base_entry.get("name") or "").strip()
                        if isinstance(base_entry, dict)
                        else ""
                    )
                    return _Candidate(
                        dimension=SCOPE_CHARACTER,
                        source="ymgal",
                        score=sim,
                        popularity=150.0,
                        payload=(cid, detail, base_entry, game, cv_name, role),
                        matched_label=(
                            str((detail or {}).get("chineseName") or "").strip()
                            or base_name
                        ),
                        via_llm=False,
                        work_verified=True,
                    )

                # 第一轮（零额外请求）：先扫全量 cidMapping 原名
                direct_match: Optional[tuple[int, dict[str, Any], Any, float]] = None
                for _, cid, rel in ordered_rels:
                    base_entry = cid_mapping.get(str(cid)) or cid_mapping.get(cid)
                    base_name = (
                        str(base_entry.get("name") or "").strip()
                        if isinstance(base_entry, dict)
                        else ""
                    )
                    if not base_name:
                        continue
                    sim = max((fuzzy_score(t, (base_name,)) for t in char_targets), default=0.0)
                    if sim >= 0.88 and (direct_match is None or sim > direct_match[3]):
                        direct_match = (cid, rel, base_entry, sim)

                if direct_match is not None:
                    cid, rel, base_entry, sim = direct_match
                    try:
                        detail = await self.ymgal.get_character_raw(session, cid)
                    except SourceError:
                        detail = None
                    found.append(_build_ym_cand(cid, rel, detail, base_entry, sim))
                    return found

                # 第二轮：并发抽查前 12 名主要角色的详情，匹配简体中文名与 extensionName（如「丛雨」「幼刀」）
                sem = asyncio.Semaphore(3)

                async def _probe_detail(
                    cid: int, rel: dict[str, Any]
                ) -> Optional[tuple[int, dict[str, Any], dict[str, Any], Any, float]]:
                    async with sem:
                        try:
                            detail = await self.ymgal.get_character_raw(session, cid)
                        except SourceError:
                            return None
                    if not detail:
                        return None
                    ext_names = [
                        str(e.get("name") or "").strip()
                        for e in (detail.get("extensionName") or [])
                        if isinstance(e, dict) and e.get("name")
                    ]
                    all_names = (
                        str(detail.get("chineseName") or "").strip(),
                        str(detail.get("name") or "").strip(),
                        *ext_names,
                    )
                    sim = max((fuzzy_score(t, all_names) for t in char_targets), default=0.0)
                    if sim >= 0.88:
                        base_entry = cid_mapping.get(str(cid)) or cid_mapping.get(cid)
                        return (cid, rel, detail, base_entry, sim)
                    return None

                probe_results = await asyncio.gather(
                    *(_probe_detail(cid, rel) for _, cid, rel in ordered_rels[:12])
                )
                valid_matches = [m for m in probe_results if m is not None]
                if valid_matches:
                    best_m = max(valid_matches, key=lambda item: item[4])
                    cid, rel, detail, base_entry, sim = best_m
                    found.append(_build_ym_cand(cid, rel, detail, base_entry, sim))
                    return found

        return found

    async def _search_ymgal_candidates(
        self,
        session: aiohttp.ClientSession,
        keyword: str,
        want_work: bool,
        want_studio: bool,
    ) -> list[_Candidate]:
        hits = await self.ymgal.search_games(session, keyword, limit=8)
        candidates: list[_Candidate] = []
        if want_work:
            for idx, hit in enumerate(hits):
                score = fuzzy_score(keyword, (hit.chinese_name, hit.name))
                # 月幕搜索接口原生支持外号/别名直出（如「罚抄」命中 Rewrite）
                if idx == 0 and len(normalize_for_match(keyword)) >= 2:
                    score = max(score, 0.66)
                if score >= _MIN_MATCH_SCORE:
                    candidates.append(
                        _Candidate(
                            dimension=SCOPE_WORK,
                            source="ymgal",
                            score=score,
                            popularity=100.0 - idx * 5.0,
                            payload=hit,
                            matched_label=hit.chinese_name or hit.name,
                        )
                    )
        if want_studio:
            seen_orgs: set[int] = set()
            for hit in hits:
                if hit.org_id and hit.org_id not in seen_orgs and hit.org_name:
                    seen_orgs.add(hit.org_id)
                    score = fuzzy_score(keyword, (hit.org_name,))
                    if score >= _MIN_MATCH_SCORE:
                        candidates.append(
                            _Candidate(
                                dimension=SCOPE_STUDIO,
                                source="ymgal",
                                score=score,
                                popularity=50.0,
                                payload=hit.org_id,
                                matched_label=hit.org_name,
                            )
                        )
        return candidates

    async def _search_bangumi_candidates(
        self,
        session: aiohttp.ClientSession,
        keyword: str,
        want_work: bool,
        want_char: bool,
        want_studio: bool,
    ) -> list[_Candidate]:
        sub_tasks: list[tuple[str, Any]] = []
        if want_work:
            sub_tasks.append(("work", self.bangumi.search_subjects(session, keyword, limit=8)))
        if want_char:
            sub_tasks.append(("char", self.bangumi.search_characters(session, keyword, limit=15)))
        if want_studio:
            sub_tasks.append(("studio", self.bangumi.search_persons(session, keyword, limit=10)))

        outcomes = await asyncio.gather(
            *(coro for _, coro in sub_tasks), return_exceptions=True
        )
        errors: list[SourceError] = []
        candidates: list[_Candidate] = []

        for (kind, _), res in zip(sub_tasks, outcomes):
            if isinstance(res, SourceError):
                errors.append(res)
                continue
            if isinstance(res, Exception):
                errors.append(SourceError(str(res)))
                continue

            if kind == "work":
                for hit in res:
                    assert isinstance(hit, BgmSubjectHit)
                    score = fuzzy_score(keyword, (hit.name_cn, hit.name))
                    if score < _MIN_MATCH_SCORE:
                        continue
                    # 明确是 Galgame/ADV 时给轻微加分，非 Galgame 普通游戏降权避免误匹配
                    adjusted = score + (0.04 if hit.is_galgame_like else -0.06)
                    adjusted = min(max(adjusted, 0.0), 1.0)
                    if adjusted >= _MIN_MATCH_SCORE:
                        candidates.append(
                            _Candidate(
                                dimension=SCOPE_WORK,
                                source="bangumi",
                                score=adjusted,
                                popularity=float(hit.rank_total),
                                payload=hit,
                                matched_label=hit.name_cn or hit.name,
                            )
                        )

            elif kind == "char":
                # Bangumi search/characters 已直接携带 infobox 与 stat.collects，无需截断到前 3 条；
                # 仅在返回项缺少别名信息时为前 2 条补拉详情。
                top_hits: list[BgmCharacterHit] = list(res[:15])
                missing_alias_indices = [
                    idx for idx, h in enumerate(top_hits[:2]) if not h.aliases
                ]
                extra_details: dict[int, dict[str, Any]] = {}
                if missing_alias_indices:
                    detail_results = await asyncio.gather(
                        *(
                            self.bangumi.get_character_detail(
                                session, top_hits[i].character_id
                            )
                            for i in missing_alias_indices
                        ),
                        return_exceptions=True,
                    )
                    for idx, det in zip(missing_alias_indices, detail_results):
                        if isinstance(det, dict):
                            extra_details[idx] = det

                for idx, hit in enumerate(top_hits):
                    aliases = list(hit.aliases)
                    if idx in extra_details:
                        extra = _extract_infobox_values(
                            extra_details[idx].get("infobox"),
                            ("简体中文名", "别名", "日文名", "纯假名", "罗马字", "英文名", "昵称"),
                        )
                        aliases.extend(extra)
                    score = fuzzy_score(keyword, (hit.name, *aliases))
                    if score >= _MIN_MATCH_SCORE:
                        display = (
                            aliases[0]
                            if aliases and has_chinese_chars(aliases[0])
                            else hit.name
                        )
                        popularity = float(hit.collects) if hit.collects > 0 else max(1.0 - idx * 0.05, 0.1)
                        candidates.append(
                            _Candidate(
                                dimension=SCOPE_CHARACTER,
                                source="bangumi",
                                score=score,
                                popularity=popularity,
                                payload=hit,
                                matched_label=display,
                            )
                        )

            elif kind == "studio":
                # 仅考虑公司/团体(type==2)或含 producer/developer 职业的条目
                studio_hits = [
                    h
                    for h in res
                    if isinstance(h, BgmPersonHit)
                    and (h.person_type == 2 or "producer" in h.career or "developer" in h.career)
                ][:6]
                missing_alias_indices = [
                    idx for idx, h in enumerate(studio_hits[:2]) if not h.aliases
                ]
                extra_person_details: dict[int, dict[str, Any]] = {}
                if missing_alias_indices:
                    person_details = await asyncio.gather(
                        *(
                            self.bangumi.get_person_detail(
                                session, studio_hits[i].person_id
                            )
                            for i in missing_alias_indices
                        ),
                        return_exceptions=True,
                    )
                    for idx, det in zip(missing_alias_indices, person_details):
                        if isinstance(det, dict):
                            extra_person_details[idx] = det

                for idx, hit in enumerate(studio_hits):
                    aliases = list(hit.aliases)
                    if idx in extra_person_details:
                        extra = _extract_infobox_values(
                            extra_person_details[idx].get("infobox"),
                            ("简体中文名", "别名"),
                        )
                        aliases.extend(extra)
                    score = fuzzy_score(keyword, (hit.name, *aliases))
                    if score >= _MIN_MATCH_SCORE:
                        display = (
                            aliases[0]
                            if aliases and has_chinese_chars(aliases[0])
                            else hit.name
                        )
                        popularity = float(hit.collects) if hit.collects > 0 else max(50.0 - idx * 5.0, 1.0)
                        candidates.append(
                            _Candidate(
                                dimension=SCOPE_STUDIO,
                                source="bangumi",
                                score=score,
                                popularity=popularity,
                                payload=hit,
                                matched_label=display,
                            )
                        )

        if errors and len(errors) == len(sub_tasks):
            raise errors[0]
        return candidates

    async def _search_vndb_candidates(
        self,
        session: aiohttp.ClientSession,
        keyword: str,
        want_work: bool,
        want_char: bool,
        want_studio: bool,
    ) -> list[_Candidate]:
        sub_tasks: list[tuple[str, Any]] = []
        if want_work:
            sub_tasks.append(("work", self.vndb.search_vns(session, keyword, limit=8)))
        if want_char:
            sub_tasks.append(("char", self.vndb.search_characters(session, keyword, limit=30)))
        if want_studio:
            sub_tasks.append(("studio", self.vndb.search_producers(session, keyword, limit=6)))

        outcomes = await asyncio.gather(
            *(coro for _, coro in sub_tasks), return_exceptions=True
        )
        errors: list[SourceError] = []
        candidates: list[_Candidate] = []

        for (kind, _), res in zip(sub_tasks, outcomes):
            if isinstance(res, SourceError):
                errors.append(res)
                continue
            if isinstance(res, Exception):
                errors.append(SourceError(str(res)))
                continue

            if kind == "work":
                for hit in res:
                    assert isinstance(hit, VndbVnHit)
                    score = fuzzy_score(keyword, (hit.title, hit.original_title, *hit.aliases))
                    if score >= _MIN_MATCH_SCORE:
                        candidates.append(
                            _Candidate(
                                dimension=SCOPE_WORK,
                                source="vndb",
                                score=score,
                                popularity=float(hit.vote_count),
                                payload=hit,
                                matched_label=hit.title,
                            )
                        )
            elif kind == "char":
                for hit in res:
                    assert isinstance(hit, VndbCharacterHit)
                    if not hit.vns:
                        continue
                    score = fuzzy_score(keyword, (hit.original_name, hit.name, *hit.aliases))
                    if score >= _MIN_MATCH_SCORE:
                        max_votes = max((int(v.get("votecount") or 0) for v in hit.vns), default=0)
                        candidates.append(
                            _Candidate(
                                dimension=SCOPE_CHARACTER,
                                source="vndb",
                                score=score,
                                popularity=float(max_votes),
                                payload=hit,
                                matched_label=hit.original_name or hit.name,
                            )
                        )
            elif kind == "studio":
                for idx, hit in enumerate(res):
                    assert isinstance(hit, VndbProducerHit)
                    score = fuzzy_score(keyword, (hit.name, hit.original_name, *hit.aliases))
                    if score >= _MIN_MATCH_SCORE:
                        candidates.append(
                            _Candidate(
                                dimension=SCOPE_STUDIO,
                                source="vndb",
                                score=score,
                                popularity=200.0 - idx * 20.0,
                                payload=hit,
                                matched_label=hit.original_name or hit.name,
                            )
                        )

        if errors and len(errors) == len(sub_tasks):
            raise errors[0]
        return candidates

    def _rank_candidates(
        self, candidates: list[_Candidate], requested_scope: str
    ) -> list[_Candidate]:
        filtered = (
            candidates
            if requested_scope == SCOPE_AUTO
            else [c for c in candidates if c.dimension == requested_scope]
        )
        if not filtered:
            return []

        # 每个维度先选出各自的最优候选（同分优先中文数据源，再看热度）
        source_priority = {"ymgal": 2, "bangumi": 1, "vndb": 0}
        # 社团查询时 VNDB 专精视觉小说且收录全量 R18，优先于无 token 的 Bangumi
        studio_source_priority = (
            {"ymgal": 2, "bangumi": 2, "vndb": 1}
            if self.settings.bangumi_access_token
            else {"ymgal": 2, "vndb": 2, "bangumi": 0}
        )

        best_by_dim: dict[str, list[_Candidate]] = {}
        for dim in (SCOPE_WORK, SCOPE_CHARACTER, SCOPE_STUDIO):
            dim_items = [c for c in filtered if c.dimension == dim]
            if not dim_items:
                continue
            prio_map = studio_source_priority if dim == SCOPE_STUDIO else source_priority

            def _dim_sort_key(c: _Candidate) -> tuple[float, int, float, float]:
                pop_bonus = 0.0
                if dim == SCOPE_CHARACTER and c.score >= 0.78 and c.popularity > 0:
                    # 统一量纲：Bangumi 收藏数通常约为 VNDB 评分人数的 1/5
                    eff_pop = c.popularity * 5.0 if c.source == "bangumi" else c.popularity
                    pop_bonus = min(math.log10(eff_pop + 1.0) * 0.036, 0.15)
                composite = round(
                    c.score
                    + prio_map.get(c.source, 0) * 0.025
                    + pop_bonus
                    + (0.04 if c.work_verified else 0.0)
                    - (0.03 if (c.via_llm and not c.work_verified) else 0.0),
                    4,
                )
                return (composite, 1 if c.work_verified else 0, c.score, c.popularity)

            dim_items.sort(key=_dim_sort_key, reverse=True)
            best_by_dim[dim] = dim_items

        if not best_by_dim:
            return []
        if requested_scope != SCOPE_AUTO:
            return best_by_dim.get(requested_scope, [])

        # 自动模式维度仲裁：分数明显更高者胜出；同分时优先作品，若角色与社团同为精确命中且角色所属作品冷门则优先社团
        dim_rank = {SCOPE_WORK: 2, SCOPE_CHARACTER: 1, SCOPE_STUDIO: 0}
        top_per_dim = [items[0] for items in best_by_dim.values()]
        ordered = sorted(
            top_per_dim,
            key=lambda c: (c.score, dim_rank[c.dimension], c.popularity),
            reverse=True,
        )
        if SCOPE_WORK in best_by_dim:
            work_cand = best_by_dim[SCOPE_WORK][0]
            if work_cand.score >= ordered[0].score - 0.04 and work_cand.score >= 0.85:
                ordered.remove(work_cand)
                ordered.insert(0, work_cand)
        if (
            ordered[0].dimension == SCOPE_CHARACTER
            and SCOPE_STUDIO in best_by_dim
        ):
            studio_cand = best_by_dim[SCOPE_STUDIO][0]
            if (
                studio_cand.score >= 0.99
                and studio_cand.score >= ordered[0].score - 0.01
                and ordered[0].popularity < 300.0
            ):
                ordered.remove(studio_cand)
                ordered.insert(0, studio_cand)

        # 追加各维度次优候选，防止首个候选（如非游戏角色或无条目条目）解析为空时无回退
        extras: list[_Candidate] = []
        for top_cand in list(ordered):
            for alt in best_by_dim.get(top_cand.dimension, [])[1:2]:
                extras.append(alt)
        return ordered + extras

    def _pick_best_candidate(
        self, candidates: list[_Candidate], requested_scope: str
    ) -> Optional[_Candidate]:
        ranked = self._rank_candidates(candidates, requested_scope)
        return ranked[0] if ranked else None

    async def _resolve_candidate(
        self, session: aiohttp.ClientSession, cand: _Candidate, *, keyword: str = ""
    ) -> Optional[LookupResult]:
        if cand.dimension == SCOPE_WORK:
            work = await self._resolve_work_candidate(session, cand)
            if work is None:
                return None
            return LookupResult(
                match_type=MATCH_WORK,
                matched_label=work.title,
                work=work,
            )

        if cand.dimension == SCOPE_CHARACTER:
            return await self._resolve_character_candidate(session, cand, keyword=keyword)

        if cand.dimension == SCOPE_STUDIO:
            return await self._resolve_studio_candidate(session, cand)

        return None

    async def _resolve_work_candidate(
        self, session: aiohttp.ClientSession, cand: _Candidate
    ) -> Optional[GalgameWork]:
        main_only = self.settings.main_characters_only
        max_chars = self.settings.max_characters
        hide_spoilers = self.settings.hide_spoilers

        work: Optional[GalgameWork] = None
        if cand.source == "ymgal":
            hit: YmgalSearchHit = cand.payload
            work = await self.ymgal.get_work_detail(
                session,
                hit.gid,
                org_name_hint=hit.org_name,
                score_hint=hit.score,
                main_only=main_only,
                max_characters=max_chars,
            )
            if (
                work is not None
                and self._is_multi_source()
                and max_chars > 1
                and len(work.characters) <= 1
            ):
                work = await self._supplement_work_characters_from_vndb(session, work)
        elif cand.source == "bangumi":
            hit_bgm: BgmSubjectHit = cand.payload
            work = await self.bangumi.get_work_detail(
                session,
                hit_bgm.subject_id,
                main_only=main_only,
                max_characters=max_chars,
            )
            if (
                work is not None
                and self._is_multi_source()
                and max_chars > 1
                and len(work.characters) <= 1
            ):
                work = await self._supplement_work_characters_from_vndb(session, work)
        elif cand.source == "vndb":
            hit_vn: VndbVnHit = cand.payload
            work = await self.vndb.get_work_detail(
                session,
                hit_vn.vn_id,
                hide_spoilers=hide_spoilers,
                main_only=main_only,
                max_characters=max_chars,
            )
            if work is not None and self._is_multi_source():
                work = await self._enrich_vndb_work_with_chinese(session, work)
        return work

    async def _supplement_work_characters_from_vndb(
        self, session: aiohttp.ClientSession, work: GalgameWork
    ) -> GalgameWork:
        """多源聚合模式下，若月幕或 Bangumi 仅收录了 0~1 名角色，自动用 VNDB 补足主要角色列表。"""
        if self._in_cooldown("vndb"):
            return work
        query_terms = [t for t in dict.fromkeys((work.original_title, work.title)) if t]
        if not query_terms:
            return work
        expected_names = (work.title, work.original_title, *work.aliases)
        try:
            hits = await self.vndb.search_vns(session, query_terms[0], limit=5)
            best = max(
                hits,
                key=lambda h: fuzzy_score(h.original_title or h.title, expected_names),
                default=None,
            )
            if best is None:
                return work
            sim = fuzzy_score(best.original_title or best.title, expected_names)
            if sim < 0.85:
                sim = max(
                    sim,
                    fuzzy_score(best.title, expected_names),
                    *(fuzzy_score(a, expected_names) for a in best.aliases),
                )
            if sim < 0.85:
                return work
            vndb_work = await self.vndb.get_work_detail(
                session,
                best.vn_id,
                hide_spoilers=self.settings.hide_spoilers,
                main_only=self.settings.main_characters_only,
                max_characters=self.settings.max_characters,
            )
            if vndb_work is not None:
                self._mark_ok("vndb")
                return _supplement_missing_characters(
                    work, vndb_work, self.settings.max_characters
                )
        except SourceError:
            self._mark_failed("vndb")
        return work

    async def _enrich_vndb_work_with_chinese(
        self, session: aiohttp.ClientSession, work: GalgameWork
    ) -> GalgameWork:
        """在多源聚合模式下，尝试用月幕或 Bangumi 补齐 VNDB 作品的中文标题、简介与角色介绍。"""
        query_terms = [
            t
            for t in dict.fromkeys((work.original_title, work.title))
            if t
        ]
        if not query_terms:
            return work

        expected_names = (work.title, work.original_title, *work.aliases)
        main_only = self.settings.main_characters_only
        max_chars = self.settings.max_characters

        # 1. 优先尝试月幕（纯中文含 R18）
        if not self._in_cooldown("ymgal"):
            try:
                hits = await self.ymgal.search_games(session, query_terms[0], limit=5)
                best_hit = max(
                    hits,
                    key=lambda h: fuzzy_score(h.name or h.chinese_name, expected_names),
                    default=None,
                )
                if best_hit is not None:
                    sim = max(
                        fuzzy_score(best_hit.name, expected_names),
                        fuzzy_score(best_hit.chinese_name, expected_names),
                    )
                    if sim >= 0.85:
                        ym_work = await self.ymgal.get_work_detail(
                            session,
                            best_hit.gid,
                            org_name_hint=best_hit.org_name,
                            score_hint=best_hit.score,
                            main_only=main_only,
                            max_characters=max_chars,
                        )
                        if ym_work is not None:
                            self._mark_ok("ymgal")
                            work = _merge_work_chinese(work, ym_work)
            except SourceError:
                self._mark_failed("ymgal")

        # 2. 若简介仍非中文，尝试用 Bangumi 补齐
        if (
            not self._in_cooldown("bangumi")
            and (
                not work.summary
                or needs_chinese_translation(work.summary)
                or any(needs_chinese_translation(c.description) for c in work.characters)
            )
        ):
            try:
                bgm_hits = await self.bangumi.search_subjects(session, query_terms[0], limit=5)
                best_bgm = max(
                    bgm_hits,
                    key=lambda h: max(
                        fuzzy_score(h.name, expected_names),
                        fuzzy_score(h.name_cn, expected_names),
                    ),
                    default=None,
                )
                if best_bgm is not None:
                    sim = max(
                        fuzzy_score(best_bgm.name, expected_names),
                        fuzzy_score(best_bgm.name_cn, expected_names),
                    )
                    if sim >= 0.88:
                        bgm_work = await self.bangumi.get_work_detail(
                            session,
                            best_bgm.subject_id,
                            main_only=main_only,
                            max_characters=max_chars,
                        )
                        if bgm_work is not None:
                            self._mark_ok("bangumi")
                            work = _merge_work_chinese(work, bgm_work)
            except SourceError:
                self._mark_failed("bangumi")

        return work

    @staticmethod
    def _merge_bgm_detail_into_profile(
        profile: CharacterProfile, bgm_detail: dict[str, Any], bgm_cid: int
    ) -> CharacterProfile:
        """将 Bangumi 角色的中文名称、中文介绍与属性融入 VNDB 角色档案，保留 VNDB 的关联作品与安全标记。"""
        infobox = bgm_detail.get("infobox")
        cn_names = _extract_infobox_values(infobox, ("简体中文名",))
        bgm_name = cn_names[0] if cn_names else str(bgm_detail.get("name") or "").strip()
        bgm_summary = clean_plain_text(str(bgm_detail.get("summary") or ""))

        name = bgm_name if (bgm_name and has_chinese_chars(bgm_name)) else profile.name
        original_name = profile.original_name
        if not original_name and profile.name and normalize_for_match(profile.name) != normalize_for_match(name):
            original_name = profile.name

        description = (
            bgm_summary
            if bgm_summary and (not profile.description or needs_chinese_translation(profile.description))
            else (profile.description or bgm_summary)
        )

        raw_gender = str(bgm_detail.get("gender") or "").strip()
        if not raw_gender:
            g_vals = _extract_infobox_values(infobox, ("性别",))
            raw_gender = g_vals[0] if g_vals else ""
        gender = profile.gender or BangumiClient._normalize_gender(raw_gender)

        b_vals = _extract_infobox_values(infobox, ("生日",))
        birthday = profile.birthday or (b_vals[0] if b_vals else "")
        if not birthday and bgm_detail.get("birth_mon") and bgm_detail.get("birth_day"):
            birthday = f"{bgm_detail['birth_mon']}月{bgm_detail['birth_day']}日"

        h_vals = _extract_infobox_values(infobox, ("身高",))
        height = profile.height or (h_vals[0] if h_vals else "")

        image_url = profile.image_url or _extract_image(bgm_detail.get("images"))
        bgm_url = f"{BGM_WEB_BASE}/character/{bgm_cid}"
        return replace(
            profile,
            name=name,
            original_name=original_name,
            gender=gender,
            birthday=birthday,
            height=height,
            description=description,
            image_url=image_url,
            is_nsfw_image=profile.is_nsfw_image or bool(bgm_detail.get("nsfw")),
            sources=tuple(dict.fromkeys((BGM_SOURCE_NAME, *profile.sources))),
            source_urls=tuple(dict.fromkeys(((BGM_SOURCE_NAME, bgm_url), *profile.source_urls))),
        )

    async def _bridge_bgm_character_to_vndb(
        self,
        session: aiohttp.ClientSession,
        hit: BgmCharacterHit,
        matched_label: str,
    ) -> Optional[LookupResult]:
        """当 Bangumi 角色条目关联的 R18 游戏被隐藏时，借用其原名/罗马音到 VNDB 获取关联作品并保留中文简介。"""
        detail = None
        try:
            detail = await self.bangumi.get_character_detail(session, hit.character_id)
        except SourceError:
            detail = None

        query_names: list[str] = []
        # 优先使用 Bangumi 原名（常为日文原名/假名，如「ムラサメ」）及罗马字/英文名去 VNDB 精准匹配
        if hit.name:
            query_names.append(hit.name)
        if detail:
            for key in ("罗马字", "日文名", "纯假名", "英文名", "别名", "简体中文名"):
                query_names.extend(_extract_infobox_values(detail.get("infobox"), (key,)))
        query_names.extend(hit.aliases)
        deduped = list(dict.fromkeys(n.strip() for n in query_names if n and n.strip()))

        for term in deduped[:5]:
            try:
                vndb_chars = await self.vndb.search_characters(session, term, limit=8)
            except SourceError:
                self._mark_failed("vndb")
                return None
            if not vndb_chars:
                continue
            best = max(
                vndb_chars,
                key=lambda c: (
                    round(fuzzy_score(term, (c.original_name, c.name, *c.aliases)), 4),
                    max((int(v.get("votecount") or 0) for v in c.vns), default=0),
                ),
            )
            sim = fuzzy_score(term, (best.original_name, best.name, *best.aliases))
            if sim >= 0.80 and best.vns:
                profile = await self.vndb.get_character_profile(
                    session,
                    best,
                    hide_spoilers=self.settings.hide_spoilers,
                    max_works=self.settings.character_max_works,
                )
                if profile is None:
                    continue
                if detail:
                    profile = self._merge_bgm_detail_into_profile(
                        profile, detail, hit.character_id
                    )
                return LookupResult(
                    match_type=MATCH_CHARACTER_PROFILE,
                    matched_label=profile.name or matched_label,
                    character=profile,
                )
        return None

    async def _enrich_vndb_character_with_ymgal(
        self, session: aiohttp.ClientSession, profile: CharacterProfile
    ) -> CharacterProfile:
        """在多源聚合模式下，借助关联主作品从月幕补齐 VNDB 角色的中文名、中文简介与立绘。"""
        if self._in_cooldown("ymgal") or not profile.appearances:
            return profile
        if (
            has_chinese_chars(profile.name)
            and profile.description
            and not needs_chinese_translation(profile.description)
        ):
            return profile

        top_app = profile.appearances[0]
        game_query = top_app.original_title or top_app.title
        if not game_query:
            return profile
        expected_game = (top_app.title, top_app.original_title)
        char_targets = tuple(n for n in (profile.name, profile.original_name) if n)

        try:
            hits = await self.ymgal.search_games(session, game_query, limit=5)
            best_hit = max(
                hits,
                key=lambda h: max(
                    fuzzy_score(h.name, expected_game),
                    fuzzy_score(h.chinese_name, expected_game),
                ),
                default=None,
            )
            if best_hit is None:
                return profile
            if (
                max(
                    fuzzy_score(best_hit.name, expected_game),
                    fuzzy_score(best_hit.chinese_name, expected_game),
                )
                < 0.85
            ):
                return profile
            raw = await self.ymgal.get_game_raw(session, best_hit.gid)
            if not raw:
                return profile
            self._mark_ok("ymgal")
            cid_mapping = raw.get("cidMapping") if isinstance(raw.get("cidMapping"), dict) else {}
            matched_cid: Optional[int] = None
            for cid_str, entry in cid_mapping.items():
                if not isinstance(entry, dict):
                    continue
                ename = str(entry.get("name") or "").strip()
                if any(fuzzy_score(t, (ename,)) >= 0.85 for t in char_targets):
                    matched_cid = YmgalClient._parse_int(cid_str)
                    break
            if matched_cid is None:
                return profile
            detail = await self.ymgal.get_character_raw(session, matched_cid)
            if not detail:
                return profile

            cn_name = str(detail.get("chineseName") or "").strip()
            orig = str(detail.get("name") or "").strip()
            ym_intro = clean_plain_text(str(detail.get("introduction") or ""))
            ym_img = str(detail.get("mainImg") or "").strip()
            gender_map = {1: "男", 2: "女", 3: "双性"}
            ym_gender = gender_map.get(detail.get("gender"), "")
            ym_bday = ""
            raw_bday = str(detail.get("birthday") or "").strip()
            if len(raw_bday) >= 10 and raw_bday[4] == "-" and raw_bday[7] == "-":
                try:
                    m, d = int(raw_bday[5:7]), int(raw_bday[8:10])
                    if 1 <= m <= 12 and 1 <= d <= 31:
                        ym_bday = f"{m}月{d}日"
                except ValueError:
                    pass

            new_name = cn_name if (cn_name and has_chinese_chars(cn_name)) else profile.name
            new_orig = orig or profile.original_name
            if normalize_for_match(new_orig) == normalize_for_match(new_name):
                new_orig = profile.original_name
            new_desc = (
                ym_intro
                if ym_intro
                and (not profile.description or needs_chinese_translation(profile.description))
                else (profile.description or ym_intro)
            )
            ym_url = f"{YMGAL_BASE}/CA{matched_cid}"
            return replace(
                profile,
                name=new_name,
                original_name=new_orig,
                gender=profile.gender or ym_gender,
                birthday=profile.birthday or ym_bday,
                description=new_desc,
                image_url=ym_img or profile.image_url,
                sources=tuple(dict.fromkeys((YMGAL_SOURCE_NAME, *profile.sources))),
                source_urls=tuple(
                    dict.fromkeys(((YMGAL_SOURCE_NAME, ym_url), *profile.source_urls))
                ),
            )
        except SourceError:
            self._mark_failed("ymgal")
        return profile

    async def _enrich_vndb_character_with_bangumi(
        self, session: aiohttp.ClientSession, profile: CharacterProfile
    ) -> CharacterProfile:
        """在多源聚合模式下，尝试用 Bangumi 补齐 VNDB 角色的中文名、中文简介与属性。"""
        if self._in_cooldown("bangumi"):
            return profile
        if has_chinese_chars(profile.name) and profile.description and not needs_chinese_translation(profile.description):
            return profile

        query = profile.name or profile.original_name
        if not query:
            return profile
        try:
            hits = await self.bangumi.search_characters(session, query, limit=4)
            for hit in hits[:2]:
                detail = await self.bangumi.get_character_detail(session, hit.character_id)
                if not detail:
                    continue
                aliases = _extract_infobox_values(
                    detail.get("infobox"), ("简体中文名", "日文名", "别名", "罗马字")
                )
                sim = fuzzy_score(query, (hit.name, *aliases))
                if sim < 0.88 and profile.original_name:
                    sim = max(sim, fuzzy_score(profile.original_name, (hit.name, *aliases)))
                if sim >= 0.88:
                    self._mark_ok("bangumi")
                    return self._merge_bgm_detail_into_profile(profile, detail, hit.character_id)
        except SourceError:
            self._mark_failed("bangumi")
        return profile

    async def _resolve_character_candidate(
        self, session: aiohttp.ClientSession, cand: _Candidate, *, keyword: str = ""
    ) -> Optional[LookupResult]:
        max_works = self.settings.character_max_works
        hide_spoilers = self.settings.hide_spoilers

        if cand.source == "bangumi":
            hit: BgmCharacterHit = cand.payload
            profile = await self.bangumi.get_character_profile(
                session, hit.character_id, max_works=max_works
            )
            if profile is None:
                # 若角色所属作品为 Bangumi 未登录隐藏的 R18 条目，在多源模式下自动桥接 VNDB；
                # 若 VNDB 同样无关联 Galgame，则返回 None（严格限定仅返回 Galgame 角色）。
                if self._is_multi_source() and not self._in_cooldown("vndb"):
                    return await self._bridge_bgm_character_to_vndb(
                        session, hit, cand.matched_label
                    )
                return None
            return LookupResult(
                match_type=MATCH_CHARACTER_PROFILE,
                matched_label=profile.name,
                character=profile,
            )

        if cand.source == "vndb":
            hit_v: VndbCharacterHit = cand.payload
            profile = await self.vndb.get_character_profile(
                session, hit_v, hide_spoilers=hide_spoilers, max_works=max_works
            )
            if profile is None:
                return None
            if self._is_multi_source():
                profile = await self._enrich_vndb_character_with_ymgal(session, profile)
                profile = await self._enrich_vndb_character_with_bangumi(session, profile)
            # 防大模型幻觉交叉校验：若候选来自未经作品校验的 LLM 别名，且中文数据源返回了与查询完全无关的中文名（如查询「丛雨」却解析出「村崎」），直接拒绝
            if (
                cand.via_llm
                and not cand.work_verified
                and keyword
                and has_chinese_chars(keyword)
                and has_chinese_chars(profile.name)
            ):
                cn_sim = fuzzy_score(keyword, (profile.name, profile.original_name))
                if cn_sim < 0.40:
                    logger.warning(
                        f"Galgame盒子拒绝疑似幻觉角色候选：查询「{keyword}」"
                        f"但解析中文名为「{profile.name}」({profile.original_name})"
                    )
                    return None
            return LookupResult(
                match_type=MATCH_CHARACTER_PROFILE,
                matched_label=profile.name,
                character=profile,
            )

        if cand.source == "ymgal":
            cid, detail, base_entry, game, cv_name, role = cand.payload
            d = detail if isinstance(detail, dict) else {}
            b = base_entry if isinstance(base_entry, dict) else {}
            orig_name = str(d.get("name") or b.get("name") or "").strip()
            cn_name = str(d.get("chineseName") or "").strip()
            display = cn_name or orig_name
            if not display:
                return None
            gender_map = {1: "男", 2: "女", 3: "双性"}
            gender = gender_map.get(d.get("gender"), "")
            birthday = ""
            raw_bday = str(d.get("birthday") or "").strip()
            if len(raw_bday) >= 10 and raw_bday[4] == "-" and raw_bday[7] == "-":
                try:
                    m, day = int(raw_bday[5:7]), int(raw_bday[8:10])
                    if 1 <= m <= 12 and 1 <= day <= 31:
                        birthday = f"{m}月{day}日"
                except ValueError:
                    pass
            g_cn = str(game.get("chineseName") or "").strip()
            g_orig = str(game.get("name") or "").strip()
            gid = YmgalClient._parse_int(game.get("gid"))
            appearance = CharacterAppearance(
                title=g_cn or g_orig,
                original_title=g_orig,
                release_date=str(game.get("releaseDate") or "").strip(),
                role=role,
                source_url=f"{YMGAL_BASE}/GA{gid}" if gid is not None else "",
            )
            ym_url = f"{YMGAL_BASE}/CA{cid}"
            profile = CharacterProfile(
                name=display,
                original_name=orig_name if normalize_for_match(orig_name) != normalize_for_match(display) else "",
                cv=cv_name,
                gender=gender,
                birthday=birthday,
                description=clean_plain_text(str(d.get("introduction") or "")),
                image_url=str(d.get("mainImg") or b.get("mainImg") or "").strip(),
                is_nsfw_image=False,
                appearances=(appearance,),
                sources=(YMGAL_SOURCE_NAME,),
                source_urls=((YMGAL_SOURCE_NAME, ym_url),),
            )
            return LookupResult(
                match_type=MATCH_CHARACTER_PROFILE,
                matched_label=profile.name,
                character=profile,
            )

        return None

    async def _enrich_vndb_studio_with_bangumi(
        self,
        session: aiohttp.ClientSession,
        studio: StudioInfo,
        producer: VndbProducerHit,
    ) -> StudioInfo:
        """在多源聚合模式下，用 Bangumi 补齐 VNDB 会社的中文名称与中文介绍。"""
        if self._in_cooldown("bangumi"):
            return studio
        if studio.description and not needs_chinese_translation(studio.description):
            return studio

        query = studio.original_name or studio.name or producer.name
        expected = (studio.name, studio.original_name, producer.name, producer.original_name, *producer.aliases)
        try:
            persons = await self.bangumi.search_persons(session, query, limit=4)
            studio_hits = [
                p
                for p in persons
                if p.person_type == 2 or "producer" in p.career or "developer" in p.career
            ]
            for person in studio_hits[:2]:
                detail = await self.bangumi.get_person_detail(session, person.person_id)
                if not detail:
                    continue
                aliases = _extract_infobox_values(detail.get("infobox"), ("简体中文名", "别名"))
                sim = max(fuzzy_score(name, (person.name, *aliases)) for name in expected if name)
                if sim >= 0.88:
                    cn_names = _extract_infobox_values(detail.get("infobox"), ("简体中文名",))
                    cn_summary = clean_plain_text(str(detail.get("summary") or ""))
                    new_name = (
                        cn_names[0]
                        if cn_names and has_chinese_chars(cn_names[0])
                        else studio.name
                    )
                    new_desc = cn_summary if cn_summary else studio.description
                    bgm_url = f"{BGM_WEB_BASE}/person/{person.person_id}"
                    self._mark_ok("bangumi")
                    return replace(
                        studio,
                        name=new_name,
                        description=new_desc,
                        sources=tuple(dict.fromkeys((BGM_SOURCE_NAME, *studio.sources))),
                        source_urls=tuple(
                            dict.fromkeys(((BGM_SOURCE_NAME, bgm_url), *studio.source_urls))
                        ),
                    )
        except SourceError:
            self._mark_failed("bangumi")
        return studio

    async def _resolve_studio_candidate(
        self, session: aiohttp.ClientSession, cand: _Candidate
    ) -> Optional[LookupResult]:
        sort_mode = self.settings.studio_work_sort
        max_works = self.settings.studio_max_works

        if cand.source == "vndb":
            producer: VndbProducerHit = cand.payload
            hits = await self.vndb.get_producer_vns(
                session,
                producer.producer_id,
                sort_mode=sort_mode,
                limit=max_works,
            )
            studio = self.vndb.build_studio_info(producer, hits)
            if self._is_multi_source():
                studio = await self._enrich_vndb_studio_with_bangumi(
                    session, studio, producer
                )
            return LookupResult(
                match_type=MATCH_STUDIO_LIST,
                matched_label=studio.name,
                studio=studio,
            )

        if cand.source == "bangumi":
            person: BgmPersonHit = cand.payload
            studio, _ = await self.bangumi.build_studio_info(
                session,
                person,
                sort_mode=sort_mode,
                limit=max_works,
            )
            return LookupResult(
                match_type=MATCH_STUDIO_LIST,
                matched_label=studio.name,
                studio=studio,
            )

        if cand.source == "ymgal":
            org_id = int(cand.payload)
            studio = await self.ymgal.get_studio_info(
                session, org_id, sort_mode=sort_mode, limit=max_works
            )
            if studio is None:
                return None
            return LookupResult(
                match_type=MATCH_STUDIO_LIST,
                matched_label=studio.name,
                studio=studio,
            )

        return None

    async def download_image(self, url: str) -> Optional[bytes]:
        cleaned = url.strip()
        if not cleaned or not cleaned.startswith(("http://", "https://")):
            return None

        async def _fetch(target_url: str) -> Optional[bytes]:
            session = await self._get_session()
            total = self.settings.request_timeout
            timeout = aiohttp.ClientTimeout(total=total, sock_connect=min(total, 6))
            headers = {
                "User-Agent": _USER_AGENT,
                "Accept": "image/avif,image/webp,image/apng,image/*,*/*;q=0.8",
            }
            if "ymgal.games" in target_url:
                headers["Referer"] = "https://www.ymgal.games/"
            elif "bgm.tv" in target_url:
                headers["Referer"] = "https://bgm.tv/"
            try:
                async with session.get(
                    target_url,
                    headers=headers,
                    proxy=self.settings.proxy or None,
                    timeout=timeout,
                ) as resp:
                    if resp.status != 200:
                        return None
                    data = await resp.read()
                    content_type = resp.headers.get("Content-Type", "")
                    return data if _is_valid_image_bytes(content_type, data) else None
            except (aiohttp.ClientError, asyncio.TimeoutError):
                return None

        return await self._image_cache.get_or_fetch(cleaned, _fetch)
