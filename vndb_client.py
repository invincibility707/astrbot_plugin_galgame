from __future__ import annotations

import asyncio
from dataclasses import dataclass
from datetime import date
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
from .text_utils import clean_vndb_markup, to_japanese_kanji_hint

VNDB_BASE = "https://api.vndb.org/kana"
VNDB_WEB_BASE = "https://vndb.org"
VNDB_SOURCE_NAME = "VNDB"
_USER_AGENT = "invincibility707/astrbot_plugin_galgame"

_VN_FIELDS = (
    "id,title,alttitle,titles{lang,title,latin,official,main},"
    "released,rating,votecount,description,"
    "developers{id,name,original},image{url,sexual,violence},"
    "tags{name,rating,spoiler,category}"
)
_VN_DETAIL_FIELDS = f"{_VN_FIELDS},va{{character{{id}},staff{{name,original}}}}"
_CHAR_FIELDS = (
    "id,name,original,aliases,description,sex,birthday,height,"
    "image{url,sexual,violence},vns{id,title,alttitle,titles{lang,title,official,main},"
    "released,rating,votecount,role,spoiler}"
)
_VN_CHAR_FIELDS = (
    "id,name,original,aliases,description,"
    "image{url,sexual,violence},vns{id,role,spoiler}"
)
_PRODUCER_FIELDS = "id,name,original,aliases,description"

_VNDB_ROLE_INFO = {
    "main": ("主角", True, 0),
    "primary": ("主要角色", True, 1),
    "side": ("配角", False, 2),
    "appears": ("客串", False, 3),
}


@dataclass(frozen=True)
class VndbVnHit:
    vn_id: str
    title: str
    original_title: str
    aliases: tuple[str, ...]
    released: str
    rating: Optional[float]
    vote_count: int
    raw: dict[str, Any]


@dataclass(frozen=True)
class VndbCharacterHit:
    char_id: str
    name: str
    original_name: str
    aliases: tuple[str, ...]
    description: str
    sex: str
    birthday: str
    height: str
    image_url: str
    is_nsfw_image: bool
    vns: tuple[dict[str, Any], ...]


@dataclass(frozen=True)
class VndbProducerHit:
    producer_id: str
    name: str
    original_name: str
    aliases: tuple[str, ...]
    description: str


def _is_nsfw_image(image_obj: Any) -> bool:
    if not isinstance(image_obj, dict):
        return False
    sexual = image_obj.get("sexual")
    violence = image_obj.get("violence")
    if isinstance(sexual, (int, float)) and sexual >= 1.0:
        return True
    if isinstance(violence, (int, float)) and violence >= 1.5:
        return True
    return False


def _pick_titles(item: dict[str, Any]) -> tuple[str, str, tuple[str, ...]]:
    en_title = str(item.get("title") or "").strip()
    alt_title = str(item.get("alttitle") or "").strip()
    titles = item.get("titles") if isinstance(item.get("titles"), list) else []

    zh_hans_official = ""
    zh_hans_any = ""
    zh_hant_any = ""
    ja_main = ""
    all_names: list[str] = []

    if en_title:
        all_names.append(en_title)
    if alt_title:
        all_names.append(alt_title)

    for entry in titles:
        if not isinstance(entry, dict):
            continue
        t = str(entry.get("title") or "").strip()
        latin = str(entry.get("latin") or "").strip()
        lang = str(entry.get("lang") or "").strip()
        if t:
            all_names.append(t)
        if latin:
            all_names.append(latin)
        if lang == "zh-Hans" and t:
            if entry.get("official") and not zh_hans_official:
                zh_hans_official = t
            if not zh_hans_any:
                zh_hans_any = t
        elif lang == "zh-Hant" and t and not zh_hant_any:
            zh_hant_any = t
        elif lang == "ja" and t and entry.get("main") and not ja_main:
            ja_main = t

    preferred = zh_hans_official or zh_hans_any or zh_hant_any or alt_title or en_title
    original = alt_title or ja_main or en_title
    aliases = tuple(dict.fromkeys(n for n in all_names if n))
    return preferred, original, aliases


def _scale_rating(raw_rating: Any) -> Optional[float]:
    if isinstance(raw_rating, (int, float)) and raw_rating > 0:
        return round(float(raw_rating) / 10.0, 2)
    return None


class VndbClient:
    """VNDB API v2 (Kana) 异步客户端。"""

    def __init__(self, settings: Settings):
        self._settings = settings

    def _timeout(self) -> aiohttp.ClientTimeout:
        total = self._settings.request_timeout
        return aiohttp.ClientTimeout(total=total, sock_connect=min(total, 6))

    def _proxy(self) -> Optional[str]:
        return self._settings.proxy or None

    async def _post(
        self, session: aiohttp.ClientSession, endpoint: str, body: dict[str, Any]
    ) -> list[dict[str, Any]]:
        url = f"{VNDB_BASE}/{endpoint}"
        headers = {
            "User-Agent": _USER_AGENT,
            "Content-Type": "application/json",
            "Accept": "application/json",
        }
        try:
            async with session.post(
                url,
                json=body,
                headers=headers,
                proxy=self._proxy(),
                timeout=self._timeout(),
            ) as resp:
                if resp.status != 200:
                    raise SourceError(f"VNDB 接口返回 HTTP {resp.status}")
                payload = await resp.json(content_type=None)
        except SourceError:
            raise
        except (aiohttp.ClientError, asyncio.TimeoutError, ValueError) as exc:
            raise SourceError(f"VNDB 接口请求异常：{exc}") from exc

        results = payload.get("results") if isinstance(payload, dict) else None
        if not isinstance(results, list):
            return []
        return [item for item in results if isinstance(item, dict)]

    async def search_vns(
        self, session: aiohttp.ClientSession, keyword: str, limit: int = 8
    ) -> list[VndbVnHit]:
        trimmed = keyword.strip()
        if not trimmed:
            return []
        rows = await self._post(
            session,
            "vn",
            {
                "filters": ["search", "=", trimmed],
                "fields": _VN_FIELDS,
                "sort": "searchrank",
                "results": min(max(limit, 1), 20),
            },
        )
        return [self._to_vn_hit(row) for row in rows if row.get("id")]

    @staticmethod
    def _to_vn_hit(row: dict[str, Any]) -> VndbVnHit:
        preferred, original, aliases = _pick_titles(row)
        return VndbVnHit(
            vn_id=str(row["id"]),
            title=preferred,
            original_title=original,
            aliases=aliases,
            released=str(row.get("released") or "").strip(),
            rating=_scale_rating(row.get("rating")),
            vote_count=int(row.get("votecount") or 0),
            raw=row,
        )

    async def search_characters(
        self, session: aiohttp.ClientSession, keyword: str, limit: int = 8
    ) -> list[VndbCharacterHit]:
        trimmed = keyword.strip()
        if not trimmed:
            return []
        rows = await self._post(
            session,
            "character",
            {
                "filters": ["search", "=", trimmed],
                "fields": _CHAR_FIELDS,
                "sort": "searchrank",
                "results": min(max(limit, 1), 40),
            },
        )
        # 日系角色名在 VNDB 原名中常含姓氏与名字之间的空格（如「朝武 芳乃」「桜小路 ルナ」）及日文汉字（如「常陸 茉子」）
        if not rows:
            variants: list[str] = []
            jp_hint = to_japanese_kanji_hint(trimmed)
            if jp_hint != trimmed:
                variants.append(jp_hint)
            if " " not in trimmed:
                # 汉字姓氏 + 假名名字的边界拆词（如「桜小路ルナ」->「桜小路 ルナ」、「冬馬かずさ」->「冬馬 かずさ」）
                for base_text in dict.fromkeys((trimmed, jp_hint)):
                    for split_idx in range(1, len(base_text)):
                        prev_ch = base_text[split_idx - 1]
                        curr_ch = base_text[split_idx]
                        if (
                            0x4E00 <= ord(prev_ch) <= 0x9FFF
                            and 0x3040 <= ord(curr_ch) <= 0x30FF
                        ):
                            variants.append(f"{base_text[:split_idx]} {base_text[split_idx:]}")
                            break
                if len(trimmed) in (3, 4, 5) and all(
                    0x3005 == ord(ch) or 0x3040 <= ord(ch) <= 0x9FFF for ch in trimmed
                ):
                    split_points = (2, 3) if len(trimmed) == 5 else (2,)
                    for sp in split_points:
                        variants.append(f"{trimmed[:sp]} {trimmed[sp:]}")
                        if jp_hint != trimmed:
                            variants.append(f"{jp_hint[:sp]} {jp_hint[sp:]}")
            for variant in dict.fromkeys(v for v in variants if v and v != trimmed):
                rows = await self._post(
                    session,
                    "character",
                    {
                        "filters": ["search", "=", variant],
                        "fields": _CHAR_FIELDS,
                        "sort": "searchrank",
                        "results": min(max(limit, 1), 20),
                    },
                )
                if rows:
                    break
        hits: list[VndbCharacterHit] = []
        sex_map = {"f": "女", "m": "男", "b": "双性"}
        for row in rows:
            cid = row.get("id")
            if not cid:
                continue
            aliases_raw = row.get("aliases")
            aliases = (
                tuple(str(a).strip() for a in aliases_raw if isinstance(a, str) and a.strip())
                if isinstance(aliases_raw, list)
                else ()
            )
            vns_raw = row.get("vns")
            vns = (
                tuple(v for v in vns_raw if isinstance(v, dict) and v.get("id"))
                if isinstance(vns_raw, list)
                else ()
            )
            raw_sex = row.get("sex")
            sex_code = (
                str(raw_sex[0]).lower()
                if isinstance(raw_sex, list) and raw_sex and raw_sex[0]
                else ""
            )
            raw_bday = row.get("birthday")
            birthday = ""
            if (
                isinstance(raw_bday, list)
                and len(raw_bday) == 2
                and all(isinstance(n, int) for n in raw_bday)
            ):
                birthday = f"{raw_bday[0]}月{raw_bday[1]}日"
            raw_height = row.get("height")
            height = f"{raw_height}cm" if isinstance(raw_height, int) and raw_height > 0 else ""
            img_obj = row.get("image") if isinstance(row.get("image"), dict) else {}

            hits.append(
                VndbCharacterHit(
                    char_id=str(cid),
                    name=str(row.get("name") or "").strip(),
                    original_name=str(row.get("original") or "").strip(),
                    aliases=aliases,
                    description=clean_vndb_markup(
                        str(row.get("description") or ""),
                        hide_spoilers=self._settings.hide_spoilers,
                    ),
                    sex=sex_map.get(sex_code, ""),
                    birthday=birthday,
                    height=height,
                    image_url=str(img_obj.get("url") or "").strip(),
                    is_nsfw_image=_is_nsfw_image(img_obj),
                    vns=vns,
                )
            )
        return hits

    async def get_character_profile(
        self,
        session: aiohttp.ClientSession,
        hit: VndbCharacterHit,
        *,
        hide_spoilers: bool = True,
        max_works: int = 5,
    ) -> Optional[CharacterProfile]:
        """根据 VNDB 角色命中项构造完整角色档案（含关联作品列表与 CV）。"""
        vns = list(hit.vns)
        if not vns:
            return None

        if hide_spoilers:
            safe_vns = [v for v in vns if int(v.get("spoiler") or 0) == 0]
            if not safe_vns:
                safe_vns = [v for v in vns if int(v.get("spoiler") or 0) <= 1]
            vns = safe_vns or vns

        def _vn_sort_key(item: dict[str, Any]) -> tuple[int, int]:
            role_key = str(item.get("role") or "")
            _, _, rank = _VNDB_ROLE_INFO.get(role_key, ("角色", False, 4))
            return (rank, -int(item.get("votecount") or 0))

        vns.sort(key=_vn_sort_key)

        # 从最主要关联作品中拉取配音 CV
        cv = ""
        top_vn_id = str(vns[0].get("id") or "")
        if top_vn_id:
            try:
                va_rows = await self._post(
                    session,
                    "vn",
                    {
                        "filters": ["id", "=", top_vn_id],
                        "fields": "va{character{id},staff{name,original}}",
                        "results": 1,
                    },
                )
                if va_rows:
                    for va in va_rows[0].get("va") or []:
                        if not isinstance(va, dict):
                            continue
                        ch = va.get("character") if isinstance(va.get("character"), dict) else {}
                        st = va.get("staff") if isinstance(va.get("staff"), dict) else {}
                        if str(ch.get("id") or "") == hit.char_id:
                            cv = str(st.get("original") or st.get("name") or "").strip()
                            if cv:
                                break
            except SourceError:
                cv = ""

        appearances: list[CharacterAppearance] = []
        seen_ids: set[str] = set()
        for vn in vns:
            vid = str(vn.get("id") or "")
            if not vid or vid in seen_ids:
                continue
            seen_ids.add(vid)
            title, original, _ = _pick_titles(vn)
            if not title:
                continue
            role_label, _, _ = _VNDB_ROLE_INFO.get(
                str(vn.get("role") or ""), ("角色", False, 4)
            )
            appearances.append(
                CharacterAppearance(
                    title=title,
                    original_title=original,
                    release_date=str(vn.get("released") or "").strip(),
                    role=role_label,
                    rating=_scale_rating(vn.get("rating")),
                    vote_count=int(vn.get("votecount") or 0),
                    source_url=f"{VNDB_WEB_BASE}/{vid}",
                )
            )
            if len(appearances) >= max_works:
                break

        if not appearances:
            return None

        display_name = hit.original_name or hit.name
        other_name = hit.name if hit.original_name and hit.name != hit.original_name else ""
        char_url = f"{VNDB_WEB_BASE}/{hit.char_id}"
        return CharacterProfile(
            name=display_name,
            original_name=other_name,
            cv=cv,
            gender=hit.sex,
            birthday=hit.birthday,
            height=hit.height,
            description=hit.description,
            image_url=hit.image_url,
            is_nsfw_image=hit.is_nsfw_image,
            appearances=tuple(appearances),
            sources=(VNDB_SOURCE_NAME,),
            source_urls=((VNDB_SOURCE_NAME, char_url),),
        )

    async def search_producers(
        self, session: aiohttp.ClientSession, keyword: str, limit: int = 8
    ) -> list[VndbProducerHit]:
        trimmed = keyword.strip()
        if not trimmed:
            return []
        rows = await self._post(
            session,
            "producer",
            {
                "filters": ["search", "=", trimmed],
                "fields": _PRODUCER_FIELDS,
                "sort": "searchrank",
                "results": min(max(limit, 1), 20),
            },
        )
        hits: list[VndbProducerHit] = []
        for row in rows:
            pid = row.get("id")
            if not pid:
                continue
            aliases_raw = row.get("aliases")
            aliases = (
                tuple(str(a).strip() for a in aliases_raw if isinstance(a, str) and a.strip())
                if isinstance(aliases_raw, list)
                else ()
            )
            hits.append(
                VndbProducerHit(
                    producer_id=str(pid),
                    name=str(row.get("name") or "").strip(),
                    original_name=str(row.get("original") or "").strip(),
                    aliases=aliases,
                    description=clean_vndb_markup(
                        str(row.get("description") or ""),
                        hide_spoilers=self._settings.hide_spoilers,
                    ),
                )
            )
        return hits

    async def get_producer_vns(
        self,
        session: aiohttp.ClientSession,
        producer_id: str,
        *,
        sort_mode: str = "top_rated",
        limit: int = 10,
    ) -> list[VndbVnHit]:
        api_sort = "released" if sort_mode == "latest" else "votecount"
        rows = await self._post(
            session,
            "vn",
            {
                "filters": ["developer", "=", ["id", "=", producer_id]],
                "fields": _VN_FIELDS,
                "sort": api_sort,
                "reverse": True,
                "results": min(max(limit + 6, 20), 40),
            },
        )
        hits = [self._to_vn_hit(row) for row in rows if row.get("id")]
        if sort_mode == "latest":
            today = date.today().isoformat()
            released_hits = [
                h for h in hits if h.released and h.released != "TBA" and h.released <= today
            ]
            if released_hits:
                released_hits.sort(key=lambda h: h.released, reverse=True)
                hits = released_hits + [h for h in hits if h not in released_hits]
        else:
            def _bayesian(h: VndbVnHit) -> float:
                score = h.rating or 0.0
                return score * (h.vote_count / (h.vote_count + 150.0))

            hits.sort(key=_bayesian, reverse=True)
        return hits[:limit]

    async def get_work_detail(
        self,
        session: aiohttp.ClientSession,
        vn_id: str,
        *,
        hide_spoilers: bool = True,
        main_only: bool = True,
        max_characters: int = 8,
        pinned_char_id: Optional[str] = None,
    ) -> Optional[GalgameWork]:
        vn_rows, char_rows = await asyncio.gather(
            self._post(
                session,
                "vn",
                {
                    "filters": ["id", "=", vn_id],
                    "fields": _VN_DETAIL_FIELDS,
                    "results": 1,
                },
            ),
            self._post(
                session,
                "character",
                {
                    "filters": ["vn", "=", ["id", "=", vn_id]],
                    "fields": _VN_CHAR_FIELDS,
                    "results": 40,
                },
            )
            if max_characters > 0
            else asyncio.sleep(0, result=[]),
        )
        if not vn_rows:
            return None

        row = vn_rows[0]
        title, original, aliases = _pick_titles(row)
        if not title:
            return None

        developers = row.get("developers") if isinstance(row.get("developers"), list) else []
        dev_names: list[str] = []
        dev_origs: list[str] = []
        for dev in developers:
            if not isinstance(dev, dict):
                continue
            d_orig = str(dev.get("original") or "").strip()
            d_name = str(dev.get("name") or "").strip()
            if d_orig or d_name:
                dev_names.append(d_orig or d_name)
                dev_origs.append(d_name or d_orig)

        va_map: dict[str, str] = {}
        for va in row.get("va") or []:
            if not isinstance(va, dict):
                continue
            ch = va.get("character") if isinstance(va.get("character"), dict) else {}
            st = va.get("staff") if isinstance(va.get("staff"), dict) else {}
            cid = ch.get("id")
            sname = str(st.get("original") or st.get("name") or "").strip()
            if cid and sname and str(cid) not in va_map:
                va_map[str(cid)] = sname

        raw_tags = row.get("tags") if isinstance(row.get("tags"), list) else []
        filtered_tags: list[tuple[float, str]] = []
        has_ero = False
        for tag in raw_tags:
            if not isinstance(tag, dict):
                continue
            cat = tag.get("category")
            if cat == "ero":
                has_ero = True
                continue
            spoiler = int(tag.get("spoiler") or 0)
            if hide_spoilers and spoiler > 0:
                continue
            tname = str(tag.get("name") or "").strip()
            trating = float(tag.get("rating") or 0.0)
            if tname and trating >= 1.5:
                filtered_tags.append((trating, tname))
        filtered_tags.sort(key=lambda pair: pair[0], reverse=True)
        tags = tuple(name for _, name in filtered_tags[:6])

        image_obj = row.get("image") if isinstance(row.get("image"), dict) else {}
        cover_url = str(image_obj.get("url") or "").strip()
        cover_nsfw = _is_nsfw_image(image_obj)

        characters = self._build_characters(
            vn_id,
            char_rows if isinstance(char_rows, list) else [],
            va_map,
            hide_spoilers=hide_spoilers,
            main_only=main_only,
            max_characters=max_characters,
            pinned_char_id=pinned_char_id,
        )

        return GalgameWork(
            title=title,
            original_title=original,
            aliases=aliases,
            developer=" / ".join(dict.fromkeys(dev_names)),
            developer_original=" / ".join(dict.fromkeys(dev_origs)),
            release_date=str(row.get("released") or "").strip(),
            rating=_scale_rating(row.get("rating")),
            vote_count=int(row.get("votecount") or 0),
            tags=tags,
            summary=clean_vndb_markup(
                str(row.get("description") or ""), hide_spoilers=hide_spoilers
            ),
            cover_url=cover_url,
            cover_is_nsfw=cover_nsfw,
            characters=tuple(characters),
            sources=(VNDB_SOURCE_NAME,),
            source_urls=((VNDB_SOURCE_NAME, f"{VNDB_WEB_BASE}/{vn_id}"),),
            restricted=True if has_ero else None,
        )

    @staticmethod
    def _build_characters(
        vn_id: str,
        rows: list[dict[str, Any]],
        va_map: dict[str, str],
        *,
        hide_spoilers: bool,
        main_only: bool,
        max_characters: int,
        pinned_char_id: Optional[str],
    ) -> list[GalgameCharacter]:
        if max_characters <= 0 or not rows:
            return []

        ranked: list[tuple[int, int, int, GalgameCharacter]] = []
        for idx, row in enumerate(rows):
            cid = str(row.get("id") or "")
            if not cid:
                continue
            vns = row.get("vns") if isinstance(row.get("vns"), list) else []
            vn_entry = next(
                (v for v in vns if isinstance(v, dict) and str(v.get("id")) == vn_id),
                None,
            )
            role_key = str(vn_entry.get("role") or "") if vn_entry else ""
            spoiler = int(vn_entry.get("spoiler") or 0) if vn_entry else 0
            is_pinned = bool(pinned_char_id and cid == pinned_char_id)

            if hide_spoilers and spoiler > 0 and not is_pinned:
                continue

            role_label, is_main, role_rank = _VNDB_ROLE_INFO.get(
                role_key, ("角色", False, 4)
            )
            if main_only and not is_main and not is_pinned:
                continue

            romaji = str(row.get("name") or "").strip()
            orig = str(row.get("original") or "").strip()
            display_name = orig or romaji
            if not display_name:
                continue

            img_obj = row.get("image") if isinstance(row.get("image"), dict) else {}
            img_url = str(img_obj.get("url") or "").strip()

            char = GalgameCharacter(
                name=display_name,
                original_name=romaji if orig and romaji != orig else "",
                role=role_label,
                is_main=is_main,
                cv=va_map.get(cid, ""),
                description=clean_vndb_markup(
                    str(row.get("description") or ""), hide_spoilers=hide_spoilers
                ),
                image_url=img_url,
                is_nsfw_image=_is_nsfw_image(img_obj),
                spoiler_level=spoiler,
                source=VNDB_SOURCE_NAME,
            )
            ranked.append((0 if is_pinned else 1, role_rank, idx, char))

        # 如果仅主要角色过滤后为空或仅剩 1 名主人公，放宽一次以补足其他主要登场角色
        if len(ranked) <= 1 and main_only and len(rows) > len(ranked):
            return VndbClient._build_characters(
                vn_id,
                rows,
                va_map,
                hide_spoilers=hide_spoilers,
                main_only=False,
                max_characters=max_characters,
                pinned_char_id=pinned_char_id,
            )

        ranked.sort(key=lambda item: (item[0], item[1], item[2]))
        return [item[3] for item in ranked[:max_characters]]

    def build_studio_info(
        self, producer: VndbProducerHit, hits: list[VndbVnHit]
    ) -> StudioInfo:
        # 优先采用中文别名作为社团显示名（例如 Yuzusoft -> 柚子社）
        zh_alias = next(
            (
                a
                for a in producer.aliases
                if any("\u4e00" <= ch <= "\u9fff" for ch in a)
                and not any("\u3040" <= ch <= "\u30ff" for ch in a)
            ),
            "",
        )
        display_name = zh_alias or producer.original_name or producer.name
        original = producer.original_name or producer.name
        related = tuple(
            RelatedWork(
                title=h.title,
                original_title=h.original_title,
                release_date=h.released,
                rating=h.rating,
                vote_count=h.vote_count,
                cover_url=str((h.raw.get("image") or {}).get("url") or "").strip()
                if isinstance(h.raw.get("image"), dict)
                else "",
                is_nsfw_image=_is_nsfw_image(h.raw.get("image")),
                source_url=f"{VNDB_WEB_BASE}/{h.vn_id}",
                source=VNDB_SOURCE_NAME,
            )
            for h in hits
        )
        studio_url = f"{VNDB_WEB_BASE}/{producer.producer_id}"
        return StudioInfo(
            name=display_name,
            original_name=original,
            description=producer.description,
            source_url=studio_url,
            source=VNDB_SOURCE_NAME,
            sources=(VNDB_SOURCE_NAME,),
            source_urls=((VNDB_SOURCE_NAME, studio_url),),
            works=related,
        )
