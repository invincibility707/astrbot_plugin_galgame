from __future__ import annotations

import asyncio
from dataclasses import dataclass
from typing import Any, Optional

import aiohttp

from .models import (
    CharacterAppearance,
    CharacterProfile,
    GalgameCharacter,
    GalgameWork,
    RelatedWork,
    SourceError,
    StudioInfo,
)
from .settings import Settings
from .text_utils import clean_plain_text

BGM_BASE = "https://api.bgm.tv/v0"
BGM_WEB_BASE = "https://bgm.tv"
BGM_SOURCE_NAME = "Bangumi"
_USER_AGENT = "invincibility707/astrbot_plugin_galgame (https://github.com/invincibility707/astrbot_plugin_galgame)"

_GALGAME_KEYWORDS = (
    "galgame",
    "gal",
    "adv",
    "视觉小说",
    "文字冒险",
    "文字恋爱",
    "恋爱冒险",
    "恋爱adv",
    "美少女游戏",
    "visual novel",
    "visualnovel",
    "nvl",
    "黄油",
    "拔作",
    "纯爱",
    "催泪",
    "萌拔",
    "废萌",
    "悬疑adv",
    "key",
    "柚子社",
    "ゆずソフト",
    "type-moon",
    "nitro+",
    "minori",
    "枕",
    "key社",
)
_NOISE_TAGS = frozenset(
    {
        "pc",
        "steam",
        "switch",
        "ns",
        "ps4",
        "ps5",
        "psv",
        "psp",
        "ps2",
        "ps3",
        "ios",
        "android",
        "汉化",
        "官中",
        "全通",
        "生肉",
    }
)
_STUDIO_STAFF_ROLES = ("开发", "制作", "开发商", "游戏开发", "原作", "企划", "发行")
_CHAR_RELATION_RANK = {"主角": 0, "主要角色": 1, "配角": 2, "客串": 3}


@dataclass(frozen=True)
class BgmSubjectHit:
    subject_id: int
    name: str
    name_cn: str
    date: str
    score: Optional[float]
    rank_total: int
    summary: str
    cover_url: str
    tags: tuple[str, ...]
    is_galgame_like: bool
    nsfw: bool


@dataclass(frozen=True)
class BgmCharacterHit:
    character_id: int
    name: str
    aliases: tuple[str, ...]
    summary: str
    image_url: str
    nsfw: bool
    collects: int = 0


@dataclass(frozen=True)
class BgmPersonHit:
    person_id: int
    name: str
    aliases: tuple[str, ...]
    person_type: int
    career: tuple[str, ...]
    short_summary: str
    collects: int = 0


def _extract_infobox_values(infobox: Any, target_keys: tuple[str, ...]) -> list[str]:
    if not isinstance(infobox, list):
        return []
    found: list[str] = []
    for entry in infobox:
        if not isinstance(entry, dict):
            continue
        key = str(entry.get("key") or "").strip()
        if key not in target_keys:
            continue
        val = entry.get("value")
        if isinstance(val, str) and val.strip():
            found.append(val.strip())
        elif isinstance(val, list):
            for item in val:
                if isinstance(item, dict):
                    text = str(item.get("v") or "").strip()
                    if text:
                        found.append(text)
                elif isinstance(item, str) and item.strip():
                    found.append(item.strip())
    return found


def _extract_image(images: Any) -> str:
    if not isinstance(images, dict):
        return ""
    for key in ("large", "common", "medium", "small"):
        val = images.get(key)
        if isinstance(val, str) and val.strip():
            return val.strip()
    return ""


def _looks_like_galgame(tags: list[str], infobox: Any = None, summary: str = "") -> bool:
    haystack = " ".join(tags).lower()
    if any(kw in haystack for kw in _GALGAME_KEYWORDS):
        return True
    game_types = _extract_infobox_values(infobox, ("游戏类型", "类型"))
    type_str = " ".join(game_types).lower()
    if any(kw in type_str for kw in _GALGAME_KEYWORDS):
        return True
    return "galgame" in summary.lower() or "视觉小说" in summary


class BangumiClient:
    """Bangumi API v0 异步客户端。"""

    def __init__(self, settings: Settings):
        self._settings = settings

    def _timeout(self) -> aiohttp.ClientTimeout:
        total = self._settings.request_timeout
        return aiohttp.ClientTimeout(total=total, sock_connect=min(total, 6))

    def _proxy(self) -> Optional[str]:
        return self._settings.proxy or None

    def _headers(self) -> dict[str, str]:
        headers = {
            "User-Agent": _USER_AGENT,
            "Accept": "application/json",
        }
        if self._settings.bangumi_access_token:
            headers["Authorization"] = f"Bearer {self._settings.bangumi_access_token}"
        return headers

    async def _request(
        self,
        session: aiohttp.ClientSession,
        method: str,
        path: str,
        *,
        params: Optional[dict[str, Any]] = None,
        json_body: Optional[dict[str, Any]] = None,
    ) -> Any:
        base = self._settings.bangumi_api_base.rstrip("/")
        url = f"{base}{path}"
        headers = self._headers()
        if json_body is not None:
            headers["Content-Type"] = "application/json"
        try:
            async with session.request(
                method,
                url,
                params=params,
                json=json_body,
                headers=headers,
                proxy=self._proxy(),
                timeout=self._timeout(),
            ) as resp:
                if resp.status == 404:
                    return None
                if resp.status != 200:
                    raise SourceError(f"Bangumi 接口返回 HTTP {resp.status}")
                return await resp.json(content_type=None)
        except SourceError:
            raise
        except (aiohttp.ClientError, asyncio.TimeoutError, ValueError) as exc:
            raise SourceError(f"Bangumi 接口请求异常：{exc}") from exc

    async def search_subjects(
        self, session: aiohttp.ClientSession, keyword: str, limit: int = 8
    ) -> list[BgmSubjectHit]:
        trimmed = keyword.strip()
        if not trimmed:
            return []
        payload = await self._request(
            session,
            "POST",
            "/search/subjects",
            params={"limit": min(max(limit, 1), 20)},
            json_body={
                "keyword": trimmed,
                "sort": "match",
                "filter": {"type": [4]},
            },
        )
        items = payload.get("data") if isinstance(payload, dict) else None
        if not isinstance(items, list):
            return []

        hits: list[BgmSubjectHit] = []
        for item in items:
            if not isinstance(item, dict):
                continue
            sid = item.get("id")
            if not isinstance(sid, int):
                continue
            raw_tags = item.get("tags") if isinstance(item.get("tags"), list) else []
            tag_names = [
                str(t.get("name") or "").strip()
                for t in raw_tags
                if isinstance(t, dict) and t.get("name")
            ]
            rating_obj = item.get("rating") if isinstance(item.get("rating"), dict) else {}
            score = rating_obj.get("score")
            total = rating_obj.get("total")
            summary = clean_plain_text(str(item.get("summary") or ""))
            hits.append(
                BgmSubjectHit(
                    subject_id=sid,
                    name=str(item.get("name") or "").strip(),
                    name_cn=str(item.get("name_cn") or "").strip(),
                    date=str(item.get("date") or "").strip(),
                    score=float(score) if isinstance(score, (int, float)) and score > 0 else None,
                    rank_total=int(total) if isinstance(total, int) else 0,
                    summary=summary,
                    cover_url=_extract_image(item.get("images"))
                    or str(item.get("image") or "").strip(),
                    tags=tuple(tag_names[:10]),
                    is_galgame_like=_looks_like_galgame(tag_names, summary=summary),
                    nsfw=bool(item.get("nsfw")),
                )
            )
        return hits

    async def search_characters(
        self, session: aiohttp.ClientSession, keyword: str, limit: int = 15
    ) -> list[BgmCharacterHit]:
        trimmed = keyword.strip()
        if not trimmed:
            return []
        payload = await self._request(
            session,
            "POST",
            "/search/characters",
            params={"limit": min(max(limit, 1), 20)},
            json_body={"keyword": trimmed},
        )
        items = payload.get("data") if isinstance(payload, dict) else None
        if not isinstance(items, list):
            return []

        hits: list[BgmCharacterHit] = []
        for item in items:
            if not isinstance(item, dict):
                continue
            cid = item.get("id")
            if not isinstance(cid, int):
                continue
            infobox = item.get("infobox")
            aliases = _extract_infobox_values(
                infobox, ("简体中文名", "别名", "日文名", "纯假名", "罗马字", "英文名", "昵称")
            )
            stat = item.get("stat") if isinstance(item.get("stat"), dict) else {}
            collects = int(stat.get("collects") or 0) if isinstance(stat.get("collects"), int) else 0
            hits.append(
                BgmCharacterHit(
                    character_id=cid,
                    name=str(item.get("name") or "").strip(),
                    aliases=tuple(dict.fromkeys(aliases)),
                    summary=clean_plain_text(str(item.get("summary") or "")),
                    image_url=_extract_image(item.get("images")),
                    nsfw=bool(item.get("nsfw")),
                    collects=collects,
                )
            )
        return hits

    async def get_character_game_subjects(
        self, session: aiohttp.ClientSession, character_id: int
    ) -> list[dict[str, Any]]:
        data = await self._request(session, "GET", f"/characters/{character_id}/subjects")
        if not isinstance(data, list):
            return []
        games = [
            item
            for item in data
            if isinstance(item, dict) and item.get("type") == 4 and isinstance(item.get("id"), int)
        ]
        games.sort(key=lambda s: _CHAR_RELATION_RANK.get(str(s.get("staff") or ""), 5))
        return games

    async def search_persons(
        self, session: aiohttp.ClientSession, keyword: str, limit: int = 8
    ) -> list[BgmPersonHit]:
        trimmed = keyword.strip()
        if not trimmed:
            return []
        payload = await self._request(
            session,
            "POST",
            "/search/persons",
            params={"limit": min(max(limit, 1), 20)},
            json_body={"keyword": trimmed},
        )
        items = payload.get("data") if isinstance(payload, dict) else None
        if not isinstance(items, list):
            return []

        hits: list[BgmPersonHit] = []
        for item in items:
            if not isinstance(item, dict):
                continue
            pid = item.get("id")
            if not isinstance(pid, int):
                continue
            career_raw = item.get("career")
            career = (
                tuple(str(c) for c in career_raw if isinstance(c, str))
                if isinstance(career_raw, list)
                else ()
            )
            infobox = item.get("infobox")
            aliases = _extract_infobox_values(infobox, ("简体中文名", "别名"))
            stat = item.get("stat") if isinstance(item.get("stat"), dict) else {}
            collects = int(stat.get("collects") or 0) if isinstance(stat.get("collects"), int) else 0
            hits.append(
                BgmPersonHit(
                    person_id=pid,
                    name=str(item.get("name") or "").strip(),
                    aliases=tuple(dict.fromkeys(aliases)),
                    person_type=int(item.get("type") or 0),
                    career=career,
                    short_summary=clean_plain_text(str(item.get("short_summary") or "")),
                    collects=collects,
                )
            )
        return hits

    async def get_person_detail(
        self, session: aiohttp.ClientSession, person_id: int
    ) -> Optional[dict[str, Any]]:
        data = await self._request(session, "GET", f"/persons/{person_id}")
        return data if isinstance(data, dict) else None

    async def get_person_game_subjects(
        self, session: aiohttp.ClientSession, person_id: int
    ) -> list[dict[str, Any]]:
        data = await self._request(session, "GET", f"/persons/{person_id}/subjects")
        if not isinstance(data, list):
            return []
        games: list[dict[str, Any]] = []
        seen: set[int] = set()
        for item in data:
            if not isinstance(item, dict) or item.get("type") != 4:
                continue
            sid = item.get("id")
            if not isinstance(sid, int) or sid in seen:
                continue
            staff = str(item.get("staff") or "")
            if staff and not any(role in staff for role in _STUDIO_STAFF_ROLES):
                continue
            seen.add(sid)
            games.append(item)
        return games

    async def get_character_detail(
        self, session: aiohttp.ClientSession, character_id: int
    ) -> Optional[dict[str, Any]]:
        data = await self._request(session, "GET", f"/characters/{character_id}")
        return data if isinstance(data, dict) else None

    async def get_character_persons(
        self, session: aiohttp.ClientSession, character_id: int
    ) -> list[dict[str, Any]]:
        data = await self._request(session, "GET", f"/characters/{character_id}/persons")
        return [item for item in data if isinstance(item, dict)] if isinstance(data, list) else []

    @staticmethod
    def _normalize_gender(raw: str) -> str:
        val = raw.strip().lower()
        if val in ("female", "f", "女", "女性"):
            return "女"
        if val in ("male", "m", "男", "男性"):
            return "男"
        return raw.strip()

    async def get_character_profile(
        self,
        session: aiohttp.ClientSession,
        character_id: int,
        *,
        max_works: int = 5,
    ) -> Optional[CharacterProfile]:
        """获取单个角色的完整档案（严格限定至少关联 1 部游戏作品）。"""
        detail, game_subjects, persons = await asyncio.gather(
            self.get_character_detail(session, character_id),
            self.get_character_game_subjects(session, character_id),
            self.get_character_persons(session, character_id),
        )
        if not detail or not game_subjects:
            return None

        infobox = detail.get("infobox")
        orig_name = str(detail.get("name") or "").strip()
        cn_names = _extract_infobox_values(infobox, ("简体中文名",))
        display_name = cn_names[0] if cn_names else orig_name
        if not display_name:
            return None

        raw_gender = str(detail.get("gender") or "").strip()
        if not raw_gender:
            g_vals = _extract_infobox_values(infobox, ("性别",))
            raw_gender = g_vals[0] if g_vals else ""
        gender = self._normalize_gender(raw_gender)

        b_vals = _extract_infobox_values(infobox, ("生日",))
        birthday = b_vals[0] if b_vals else ""
        if not birthday and detail.get("birth_mon") and detail.get("birth_day"):
            birthday = f"{detail['birth_mon']}月{detail['birth_day']}日"

        h_vals = _extract_infobox_values(infobox, ("身高",))
        height = h_vals[0] if h_vals else ""

        # 提取配音 CV（优先匹配关联游戏条目）
        game_id_set = {int(s["id"]) for s in game_subjects if isinstance(s.get("id"), int)}
        cv_names: list[str] = []
        for p in persons:
            pname = str(p.get("name") or "").strip()
            if not pname:
                continue
            sid = p.get("subject_id")
            if isinstance(sid, int) and sid in game_id_set:
                cv_names.append(pname)
        if not cv_names:
            for p in persons:
                pname = str(p.get("name") or "").strip()
                if pname:
                    cv_names.append(pname)
                    break
        cv = " / ".join(dict.fromkeys(cv_names[:2]))

        # 并发补拉前若干部关联游戏的发售日与评分，便于排序和展示
        sem = asyncio.Semaphore(4)
        sample = game_subjects[: max(max_works + 3, 8)]

        async def _load_app(item: dict[str, Any]) -> CharacterAppearance:
            sid = int(item["id"])
            role = str(item.get("staff") or "").strip()
            orig = str(item.get("name") or "").strip()
            cn = str(item.get("name_cn") or "").strip()
            release_date = ""
            score: Optional[float] = None
            total = 0
            async with sem:
                try:
                    subj = await self._request(session, "GET", f"/subjects/{sid}")
                except SourceError:
                    subj = None
            if isinstance(subj, dict):
                orig = str(subj.get("name") or orig).strip()
                cn = str(subj.get("name_cn") or cn).strip()
                release_date = str(subj.get("date") or "").strip()
                r = subj.get("rating") if isinstance(subj.get("rating"), dict) else {}
                raw_score = r.get("score")
                if isinstance(raw_score, (int, float)) and raw_score > 0:
                    score = float(raw_score)
                if isinstance(r.get("total"), int):
                    total = int(r["total"])
            return CharacterAppearance(
                title=cn or orig,
                original_title=orig,
                release_date=release_date,
                role=role,
                rating=score,
                vote_count=total,
                source_url=f"{BGM_WEB_BASE}/subject/{sid}",
            )

        appearances = list(await asyncio.gather(*(_load_app(item) for item in sample)))
        appearances.sort(
            key=lambda a: (_CHAR_RELATION_RANK.get(a.role, 5), -a.vote_count)
        )

        return CharacterProfile(
            name=display_name,
            original_name=orig_name,
            cv=cv,
            gender=gender,
            birthday=birthday,
            height=height,
            description=clean_plain_text(str(detail.get("summary") or "")),
            image_url=_extract_image(detail.get("images")),
            is_nsfw_image=bool(detail.get("nsfw")),
            appearances=tuple(appearances[:max_works]),
            sources=(BGM_SOURCE_NAME,),
            source_urls=((BGM_SOURCE_NAME, f"{BGM_WEB_BASE}/character/{character_id}"),),
        )

    async def get_work_detail(
        self,
        session: aiohttp.ClientSession,
        subject_id: int,
        *,
        main_only: bool = True,
        max_characters: int = 8,
        pinned_character_id: Optional[int] = None,
    ) -> Optional[GalgameWork]:
        subject, raw_chars = await asyncio.gather(
            self._request(session, "GET", f"/subjects/{subject_id}"),
            self._request(session, "GET", f"/subjects/{subject_id}/characters"),
        )
        if not isinstance(subject, dict):
            return None

        orig_name = str(subject.get("name") or "").strip()
        cn_name = str(subject.get("name_cn") or "").strip()
        title = cn_name or orig_name
        if not title:
            return None

        infobox = subject.get("infobox")
        aliases = _extract_infobox_values(infobox, ("别名",))
        devs = _extract_infobox_values(infobox, ("开发", "开发商", "制作"))
        if not devs:
            devs = _extract_infobox_values(infobox, ("发行",))
        developer = " / ".join(dict.fromkeys(devs))[:80] if devs else ""

        rating_obj = subject.get("rating") if isinstance(subject.get("rating"), dict) else {}
        score = rating_obj.get("score")
        total = rating_obj.get("total")

        raw_tags = subject.get("tags") if isinstance(subject.get("tags"), list) else []
        clean_tags: list[str] = []
        for tag in raw_tags:
            if not isinstance(tag, dict):
                continue
            tname = str(tag.get("name") or "").strip()
            if tname and tname.lower() not in _NOISE_TAGS:
                clean_tags.append(tname)
            if len(clean_tags) >= 6:
                break

        characters = await self._build_characters(
            session,
            raw_chars if isinstance(raw_chars, list) else [],
            main_only=main_only,
            max_characters=max_characters,
            pinned_character_id=pinned_character_id,
        )

        return GalgameWork(
            title=title,
            original_title=orig_name,
            aliases=tuple(dict.fromkeys(aliases)),
            developer=developer,
            release_date=str(subject.get("date") or "").strip(),
            rating=float(score) if isinstance(score, (int, float)) and score > 0 else None,
            vote_count=int(total) if isinstance(total, int) else 0,
            tags=tuple(clean_tags),
            summary=clean_plain_text(str(subject.get("summary") or "")),
            cover_url=_extract_image(subject.get("images")),
            cover_is_nsfw=bool(subject.get("nsfw")),
            characters=tuple(characters),
            sources=(BGM_SOURCE_NAME,),
            source_urls=((BGM_SOURCE_NAME, f"{BGM_WEB_BASE}/subject/{subject_id}"),),
            restricted=bool(subject.get("nsfw")),
        )

    async def _build_characters(
        self,
        session: aiohttp.ClientSession,
        raw_chars: list[Any],
        *,
        main_only: bool,
        max_characters: int,
        pinned_character_id: Optional[int],
    ) -> list[GalgameCharacter]:
        if max_characters <= 0 or not raw_chars:
            return []

        valid = [c for c in raw_chars if isinstance(c, dict) and isinstance(c.get("id"), int)]
        if not valid:
            return []

        def _sort_key(item: dict[str, Any]) -> tuple[int, int]:
            is_pinned = 0 if (pinned_character_id and item.get("id") == pinned_character_id) else 1
            rel = str(item.get("relation") or "")
            return (is_pinned, _CHAR_RELATION_RANK.get(rel, 5))

        valid.sort(key=_sort_key)
        if main_only:
            mains = [
                c
                for c in valid
                if c.get("relation") in ("主角", "主要角色")
                or (pinned_character_id and c.get("id") == pinned_character_id)
            ]
            # 若仅 1 名角色标为主角（例如只标了男主），顺位补足其余角色避免遗漏主要女主
            selected = mains if len(mains) >= 2 else valid
        else:
            selected = valid
        selected = selected[:max_characters]

        sem = asyncio.Semaphore(3)

        async def _load_one(item: dict[str, Any]) -> Optional[GalgameCharacter]:
            cid = item["id"]
            orig_name = str(item.get("name") or "").strip()
            relation = str(item.get("relation") or "").strip()
            summary = clean_plain_text(str(item.get("summary") or ""))
            img_url = _extract_image(item.get("images"))
            actors = item.get("actors") if isinstance(item.get("actors"), list) else []
            cv_name = ""
            if actors and isinstance(actors[0], dict):
                cv_name = str(actors[0].get("name") or "").strip()

            display_name = orig_name
            is_nsfw_img = False
            # 补充简体中文名或缺失的简介
            async with sem:
                try:
                    detail = await self.get_character_detail(session, cid)
                except SourceError:
                    detail = None
            if detail:
                cn_names = _extract_infobox_values(detail.get("infobox"), ("简体中文名",))
                if cn_names:
                    display_name = cn_names[0]
                if not summary:
                    summary = clean_plain_text(str(detail.get("summary") or ""))
                if not img_url:
                    img_url = _extract_image(detail.get("images"))
                is_nsfw_img = bool(detail.get("nsfw"))

            if not display_name:
                return None
            return GalgameCharacter(
                name=display_name,
                original_name=orig_name,
                role=relation or "角色",
                is_main=relation in ("主角", "主要角色"),
                cv=cv_name,
                description=summary,
                image_url=img_url,
                is_nsfw_image=is_nsfw_img,
                spoiler_level=0,
                source=BGM_SOURCE_NAME,
            )

        results = await asyncio.gather(*(_load_one(c) for c in selected))
        return [char for char in results if char is not None]

    async def build_studio_info(
        self,
        session: aiohttp.ClientSession,
        person_hit: BgmPersonHit,
        *,
        sort_mode: str = "top_rated",
        limit: int = 8,
    ) -> tuple[StudioInfo, list[int]]:
        detail, raw_games = await asyncio.gather(
            self.get_person_detail(session, person_hit.person_id),
            self.get_person_game_subjects(session, person_hit.person_id),
        )
        cn_names = _extract_infobox_values(
            detail.get("infobox") if detail else None, ("简体中文名",)
        )
        display_name = cn_names[0] if cn_names else person_hit.name
        summary = clean_plain_text(
            str((detail.get("summary") if detail else "") or person_hit.short_summary)
        )

        # 并行获取游戏详情以便拿到评分、发售日期与封面
        sem = asyncio.Semaphore(4)
        sample = raw_games[: max(limit + 6, 16)]

        async def _load_subj(item: dict[str, Any]) -> Optional[dict[str, Any]]:
            sid = item["id"]
            async with sem:
                try:
                    subj = await self._request(session, "GET", f"/subjects/{sid}")
                except SourceError:
                    return None
                return subj if isinstance(subj, dict) else None

        details = await asyncio.gather(*(_load_subj(g) for g in sample))
        enriched = [d for d in details if d is not None]

        if sort_mode == "latest":
            enriched.sort(key=lambda d: str(d.get("date") or ""), reverse=True)
        else:
            def _bayesian(d: dict[str, Any]) -> float:
                r = d.get("rating") if isinstance(d.get("rating"), dict) else {}
                score = float(r.get("score") or 0.0)
                total = int(r.get("total") or 0)
                return score * (total / (total + 100.0))

            enriched.sort(key=_bayesian, reverse=True)

        related: list[RelatedWork] = []
        subject_ids: list[int] = []
        for subj in enriched[:limit]:
            sid = subj.get("id")
            if not isinstance(sid, int):
                continue
            r = subj.get("rating") if isinstance(subj.get("rating"), dict) else {}
            score = r.get("score")
            total = r.get("total")
            orig = str(subj.get("name") or "").strip()
            cn = str(subj.get("name_cn") or "").strip()
            subject_ids.append(sid)
            related.append(
                RelatedWork(
                    title=cn or orig,
                    original_title=orig,
                    release_date=str(subj.get("date") or "").strip(),
                    rating=float(score) if isinstance(score, (int, float)) and score > 0 else None,
                    vote_count=int(total) if isinstance(total, int) else 0,
                    cover_url=_extract_image(subj.get("images")),
                    is_nsfw_image=bool(subj.get("nsfw")),
                    source_url=f"{BGM_WEB_BASE}/subject/{sid}",
                    source=BGM_SOURCE_NAME,
                )
            )

        studio_url = f"{BGM_WEB_BASE}/person/{person_hit.person_id}"
        studio = StudioInfo(
            name=display_name,
            original_name=person_hit.name,
            description=summary,
            source_url=studio_url,
            source=BGM_SOURCE_NAME,
            sources=(BGM_SOURCE_NAME,),
            source_urls=((BGM_SOURCE_NAME, studio_url),),
            works=tuple(related),
        )
        return studio, subject_ids
