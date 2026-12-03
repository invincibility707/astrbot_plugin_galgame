from __future__ import annotations

import asyncio
from dataclasses import dataclass
from time import monotonic
from typing import Any, Optional

import aiohttp

from .models import GalgameCharacter, GalgameWork, RelatedWork, SourceError, StudioInfo
from .settings import Settings
from .text_utils import clean_plain_text

YMGAL_BASE = "https://www.ymgal.games"
YMGAL_SOURCE_NAME = "月幕Galgame"
_USER_AGENT = "invincibility707/astrbot_plugin_galgame"


@dataclass(frozen=True)
class YmgalSearchHit:
    gid: int
    name: str
    chinese_name: str
    org_id: Optional[int]
    org_name: str
    release_date: str
    main_img: str
    score: str


class YmgalClient:
    """月幕 Galgame（YMGal）开放档案 API v1 异步客户端。"""

    def __init__(self, settings: Settings):
        self._settings = settings
        self._token: Optional[str] = None
        self._token_expires_at: float = 0.0
        self._token_lock = asyncio.Lock()

    def _timeout(self) -> aiohttp.ClientTimeout:
        total = self._settings.request_timeout
        return aiohttp.ClientTimeout(total=total, sock_connect=min(total, 6))

    def _proxy(self) -> Optional[str]:
        return self._settings.proxy or None

    async def _fetch_token(
        self, session: aiohttp.ClientSession, *, force_refresh: bool = False
    ) -> str:
        async with self._token_lock:
            now = monotonic()
            if (
                not force_refresh
                and self._token
                and now < self._token_expires_at - 30.0
            ):
                return self._token

            params = {
                "grant_type": "client_credentials",
                "client_id": self._settings.ymgal_client_id,
                "client_secret": self._settings.ymgal_client_secret,
                "scope": "public",
            }
            url = f"{YMGAL_BASE}/oauth/token"
            try:
                async with session.get(
                    url,
                    params=params,
                    headers={"User-Agent": _USER_AGENT},
                    proxy=self._proxy(),
                    timeout=self._timeout(),
                ) as resp:
                    if resp.status != 200:
                        raise SourceError(f"月幕 OAuth 鉴权失败（HTTP {resp.status}）")
                    payload = await resp.json(content_type=None)
            except SourceError:
                raise
            except (aiohttp.ClientError, asyncio.TimeoutError, ValueError) as exc:
                raise SourceError(f"月幕 OAuth 请求失败：{exc}") from exc

            token = payload.get("access_token") if isinstance(payload, dict) else None
            if not token:
                err = (
                    payload.get("error_description") or payload.get("error")
                    if isinstance(payload, dict)
                    else "未知错误"
                )
                raise SourceError(f"月幕 OAuth 未返回有效 token：{err}")

            expires_in = payload.get("expires_in")
            ttl = float(expires_in) if isinstance(expires_in, (int, float)) else 3500.0
            self._token = str(token)
            self._token_expires_at = monotonic() + max(60.0, ttl)
            return self._token

    async def _request_json(
        self,
        session: aiohttp.ClientSession,
        path: str,
        params: dict[str, Any],
    ) -> Any:
        url = f"{YMGAL_BASE}{path}"
        for attempt in range(2):
            token = await self._fetch_token(session, force_refresh=(attempt == 1))
            headers = {
                "Accept": "application/json;charset=utf-8",
                "Authorization": f"Bearer {token}",
                "version": "1",
                "User-Agent": _USER_AGENT,
            }
            try:
                async with session.get(
                    url,
                    params=params,
                    headers=headers,
                    proxy=self._proxy(),
                    timeout=self._timeout(),
                ) as resp:
                    if resp.status in (401, 403) and attempt == 0:
                        self._token = None
                        continue
                    if resp.status == 429 and attempt == 0:
                        await asyncio.sleep(0.5)
                        continue
                    if resp.status != 200:
                        raise SourceError(f"月幕接口返回 HTTP {resp.status}")
                    body = await resp.json(content_type=None)
            except SourceError:
                raise
            except (aiohttp.ClientError, asyncio.TimeoutError, ValueError) as exc:
                raise SourceError(f"月幕接口请求异常：{exc}") from exc

            if not isinstance(body, dict):
                raise SourceError("月幕接口返回格式异常")
            code = body.get("code")
            if code in (401, 403) and attempt == 0:
                self._token = None
                continue
            if code == 429 and attempt == 0:
                await asyncio.sleep(0.5)
                continue
            if code == 614 or code == 404:
                return None
            if not body.get("success") or code != 0:
                msg = body.get("msg") or f"code={code}"
                raise SourceError(f"月幕接口业务错误：{msg}")
            return body.get("data")
        raise SourceError("月幕接口鉴权重试失败")

    async def search_games(
        self, session: aiohttp.ClientSession, keyword: str, limit: int = 8
    ) -> list[YmgalSearchHit]:
        trimmed = keyword.strip()[:90]
        if not trimmed:
            return []
        data = await self._request_json(
            session,
            "/open/archive/search-game",
            {
                "mode": "list",
                "keyword": trimmed,
                "pageNum": 1,
                "pageSize": min(max(limit, 1), 20),
            },
        )
        if not isinstance(data, dict):
            return []
        items = data.get("result")
        if not isinstance(items, list):
            return []

        hits: list[YmgalSearchHit] = []
        for item in items:
            if not isinstance(item, dict):
                continue
            gid = item.get("id") or item.get("gid")
            if not isinstance(gid, int):
                continue
            org_id = item.get("orgId")
            hits.append(
                YmgalSearchHit(
                    gid=gid,
                    name=str(item.get("name") or "").strip(),
                    chinese_name=str(item.get("chineseName") or "").strip(),
                    org_id=org_id if isinstance(org_id, int) and org_id > 0 else None,
                    org_name=str(item.get("orgName") or "").strip(),
                    release_date=str(item.get("releaseDate") or "").strip(),
                    main_img=str(item.get("mainImg") or "").strip(),
                    score=str(item.get("score") or "").strip(),
                )
            )
        return hits

    async def get_game_raw(
        self, session: aiohttp.ClientSession, gid: int
    ) -> Optional[dict[str, Any]]:
        data = await self._request_json(session, "/open/archive", {"gid": gid})
        return data if isinstance(data, dict) and isinstance(data.get("game"), dict) else None

    async def get_character_raw(
        self, session: aiohttp.ClientSession, cid: int
    ) -> Optional[dict[str, Any]]:
        data = await self._request_json(session, "/open/archive", {"cid": cid})
        if isinstance(data, dict) and isinstance(data.get("character"), dict):
            return data["character"]
        return None

    async def get_org_raw(
        self, session: aiohttp.ClientSession, org_id: int
    ) -> Optional[dict[str, Any]]:
        data = await self._request_json(session, "/open/archive", {"orgId": org_id})
        if isinstance(data, dict) and isinstance(data.get("org"), dict):
            return data["org"]
        return None

    async def get_org_games_raw(
        self, session: aiohttp.ClientSession, org_id: int
    ) -> list[dict[str, Any]]:
        data = await self._request_json(session, "/open/archive/game", {"orgId": org_id})
        return [item for item in data if isinstance(item, dict)] if isinstance(data, list) else []

    async def get_work_detail(
        self,
        session: aiohttp.ClientSession,
        gid: int,
        *,
        org_name_hint: str = "",
        score_hint: str = "",
        main_only: bool = True,
        max_characters: int = 8,
    ) -> Optional[GalgameWork]:
        raw = await self.get_game_raw(session, gid)
        if raw is None:
            return None

        game = raw["game"]
        cid_mapping = raw.get("cidMapping") if isinstance(raw.get("cidMapping"), dict) else {}
        pid_mapping = raw.get("pidMapping") if isinstance(raw.get("pidMapping"), dict) else {}

        orig_name = str(game.get("name") or "").strip()
        cn_name = str(game.get("chineseName") or "").strip()
        title = cn_name or orig_name
        if not title:
            return None

        aliases: list[str] = []
        for ext in game.get("extensionName") or []:
            if isinstance(ext, dict) and ext.get("name"):
                aliases.append(str(ext["name"]).strip())

        developer = org_name_hint
        developer_original = ""
        dev_id = game.get("developerId")
        if isinstance(dev_id, int) and dev_id > 0:
            try:
                org = await self.get_org_raw(session, dev_id)
            except SourceError:
                org = None
            if org:
                org_cn = str(org.get("chineseName") or "").strip()
                org_orig = str(org.get("name") or "").strip()
                developer = org_cn or org_orig or developer
                developer_original = org_orig

        tags: list[str] = []
        type_desc = str(game.get("typeDesc") or "").strip()
        if type_desc:
            tags.append(type_desc)
        if game.get("haveChinese"):
            tags.append("支持中文")
        if game.get("restricted") is True:
            tags.append("R18")
        elif game.get("restricted") is False:
            tags.append("全年龄")

        rating: Optional[float] = None
        if score_hint:
            try:
                parsed_score = float(score_hint)
                if 0 < parsed_score <= 10:
                    rating = parsed_score
            except ValueError:
                pass

        characters = await self._build_characters(
            session,
            game.get("characters") or [],
            cid_mapping,
            pid_mapping,
            main_only=main_only,
            max_characters=max_characters,
        )

        return GalgameWork(
            title=title,
            original_title=orig_name,
            aliases=tuple(dict.fromkeys(a for a in aliases if a)),
            developer=developer,
            developer_original=developer_original,
            release_date=str(game.get("releaseDate") or "").strip(),
            rating=rating,
            tags=tuple(tags[:6]),
            summary=clean_plain_text(str(game.get("introduction") or "")),
            cover_url=str(game.get("mainImg") or "").strip(),
            cover_is_nsfw=False,
            characters=tuple(characters),
            sources=(YMGAL_SOURCE_NAME,),
            source_urls=((YMGAL_SOURCE_NAME, f"{YMGAL_BASE}/GA{gid}"),),
            restricted=game.get("restricted") if isinstance(game.get("restricted"), bool) else None,
        )

    @staticmethod
    def _parse_int(value: Any) -> Optional[int]:
        if isinstance(value, bool):
            return None
        if isinstance(value, int):
            return value
        if isinstance(value, str) and value.strip().isdigit():
            return int(value.strip())
        return None

    async def _build_characters(
        self,
        session: aiohttp.ClientSession,
        relations: list[Any],
        cid_mapping: dict[str, Any],
        pid_mapping: dict[str, Any],
        *,
        main_only: bool,
        max_characters: int,
    ) -> list[GalgameCharacter]:
        if max_characters <= 0 or not relations:
            return []

        valid_rels: list[tuple[int, int, dict[str, Any]]] = []
        for idx, rel in enumerate(relations):
            if not isinstance(rel, dict):
                continue
            cid = self._parse_int(rel.get("cid"))
            if cid is None:
                continue
            pos = self._parse_int(rel.get("characterPosition"))
            valid_rels.append((cid, pos if pos is not None else 99, rel))
        if not valid_rels:
            return []

        main_rels = [item for item in valid_rels if item[1] == 1]
        # 月幕部分作品仅将单一主人公标为 1（主角），其余可攻略女主标为 2（配角）。
        # 当标记为 1 的角色 <= 1 人时，不能丢弃 position=2 的主要女主，应顺位补足。
        other_rels = [item for item in valid_rels if item[1] != 1]
        other_rels.sort(key=lambda item: (0 if item[1] == 2 else 1))

        if main_only and len(main_rels) >= 2:
            selected = main_rels[:max_characters]
            promote_pos2 = False
        else:
            selected = (main_rels + other_rels)[:max_characters]
            promote_pos2 = len(main_rels) <= 1

        sem = asyncio.Semaphore(2)

        async def _load_one(item: tuple[int, int, dict[str, Any]]) -> Optional[GalgameCharacter]:
            cid, pos, rel = item
            cv_id = self._parse_int(rel.get("cvId"))
            is_main = pos == 1 or (promote_pos2 and pos == 2)
            if pos == 1:
                role = "主角"
            elif promote_pos2 and pos == 2:
                role = "主要角色"
            else:
                role = "配角"

            cv_name = ""
            if cv_id is not None:
                cv_entry = pid_mapping.get(str(cv_id)) or pid_mapping.get(cv_id)
                if isinstance(cv_entry, dict):
                    cv_name = str(cv_entry.get("name") or "").strip()

            base_entry = cid_mapping.get(str(cid)) or cid_mapping.get(cid)
            fallback_name = (
                str(base_entry.get("name") or "").strip()
                if isinstance(base_entry, dict)
                else ""
            )
            fallback_img = (
                str(base_entry.get("mainImg") or "").strip()
                if isinstance(base_entry, dict)
                else ""
            )

            detail: Optional[dict[str, Any]] = None
            async with sem:
                try:
                    detail = await self.get_character_raw(session, cid)
                except SourceError:
                    detail = None

            if detail:
                orig = str(detail.get("name") or fallback_name).strip()
                cn = str(detail.get("chineseName") or "").strip()
                display = cn or orig
                intro = clean_plain_text(str(detail.get("introduction") or ""))
                img = str(detail.get("mainImg") or fallback_img).strip()
            else:
                orig = fallback_name
                display = fallback_name
                intro = ""
                img = fallback_img

            if not display:
                return None
            return GalgameCharacter(
                name=display,
                original_name=orig,
                role=role,
                is_main=is_main,
                cv=cv_name,
                description=intro,
                image_url=img,
                is_nsfw_image=False,
                spoiler_level=0,
                source=YMGAL_SOURCE_NAME,
            )

        results = await asyncio.gather(*(_load_one(item) for item in selected))
        return [char for char in results if char is not None]

    async def get_studio_info(
        self,
        session: aiohttp.ClientSession,
        org_id: int,
        *,
        sort_mode: str = "top_rated",
        limit: int = 10,
    ) -> Optional[StudioInfo]:
        org, games = await asyncio.gather(
            self.get_org_raw(session, org_id),
            self.get_org_games_raw(session, org_id),
        )
        if not org:
            return None

        orig = str(org.get("name") or "").strip()
        cn = str(org.get("chineseName") or "").strip()
        name = cn or orig
        if not name:
            return None

        related: list[RelatedWork] = []
        for item in games:
            gid = item.get("gid")
            g_cn = str(item.get("chineseName") or "").strip()
            g_orig = str(item.get("name") or "").strip()
            g_title = g_cn or g_orig
            if not g_title:
                continue
            related.append(
                RelatedWork(
                    title=g_title,
                    original_title=g_orig,
                    release_date=str(item.get("releaseDate") or "").strip(),
                    cover_url=str(item.get("mainImg") or "").strip(),
                    source_url=f"{YMGAL_BASE}/GA{gid}" if isinstance(gid, int) else "",
                    source=YMGAL_SOURCE_NAME,
                )
            )
        related.sort(key=lambda w: w.release_date or "", reverse=True)
        studio_url = f"{YMGAL_BASE}/OA{org_id}"
        return StudioInfo(
            name=name,
            original_name=orig,
            description=clean_plain_text(str(org.get("introduction") or "")),
            source_url=studio_url,
            source=YMGAL_SOURCE_NAME,
            sources=(YMGAL_SOURCE_NAME,),
            source_urls=((YMGAL_SOURCE_NAME, studio_url),),
            works=tuple(related[:limit]),
        )
