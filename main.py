from __future__ import annotations

import asyncio
import hashlib
import json
import re
from dataclasses import replace
from typing import Any, Optional

from astrbot.api import AstrBotConfig, logger
from astrbot.api.event import AstrMessageEvent, MessageChain, filter
from astrbot.api.message_components import Image, Node, Nodes, Plain
from astrbot.api.star import Context, Star

from .aggregator import GalgameAggregator
from .cache import TTLCache
from .matching import parse_gal_command
from .models import (
    MATCH_CHARACTER_PROFILE,
    MATCH_STUDIO_LIST,
    SCOPE_CHARACTER,
    SCOPE_STUDIO,
    SCOPE_WORK,
    CharacterProfile,
    GalgameCharacter,
    GalgameWork,
    LookupResult,
    ParsedQuery,
    RelatedWork,
    SourceError,
    StudioInfo,
)
from .settings import Settings
from .text_utils import (
    needs_chinese_translation,
    normalize_for_match,
    truncate_text,
)

PLUGIN_NAME = "Galgame盒子"
_JSON_FENCE = re.compile(r"```(?:json)?\s*(\{.*?\})\s*```", re.DOTALL)
_THINK_BLOCK = re.compile(r"<think>.*?</think>", re.IGNORECASE | re.DOTALL)
_TRANSLATE_TIMEOUT_SECONDS = 30.0
_ALIAS_TIMEOUT_SECONDS = 12.0


def command_body(event: AstrMessageEvent) -> str:
    """提取指令后的完整查询文本，保留多词名称中的空格。"""
    parts = event.get_message_str().split(maxsplit=1)
    return parts[1].strip() if len(parts) == 2 else ""


def _parse_json_object(raw_text: str) -> Optional[dict[str, Any]]:
    if not raw_text:
        return None
    text = _THINK_BLOCK.sub("", raw_text).strip()
    if not text:
        return None
    fence = _JSON_FENCE.search(text)
    if fence:
        try:
            parsed = json.loads(fence.group(1))
            if isinstance(parsed, dict):
                return parsed
        except ValueError:
            pass
    decoder = json.JSONDecoder()
    pos = 0
    while True:
        start = text.find("{", pos)
        if start == -1:
            return None
        try:
            obj, _ = decoder.raw_decode(text, start)
            if isinstance(obj, dict):
                return obj
        except ValueError:
            pass
        pos = start + 1


def _extract_llm_text(resp: Any) -> str:
    if resp is None:
        return ""
    for attr in ("completion_text", "text", "content"):
        val = getattr(resp, attr, None)
        if isinstance(val, str) and val.strip():
            return val.strip()
    result_chain = getattr(resp, "result_chain", None)
    get_plain = getattr(result_chain, "get_plain_text", None)
    if callable(get_plain):
        try:
            plain = get_plain()
            if isinstance(plain, str) and plain.strip():
                return plain.strip()
        except Exception:
            pass
    if isinstance(resp, str):
        return resp.strip()
    return ""


class JimiGalgamePlugin(Star):
    """Galgame盒子：支持 /gal作品、/gal角色、/gal会社 模糊查询。"""

    def __init__(self, context: Context, config: Optional[AstrBotConfig] = None):
        super().__init__(context)
        self.settings = Settings.from_config(config)
        self.aggregator = GalgameAggregator(self.settings)
        self._query_slots = asyncio.Semaphore(self.settings.concurrency)
        self._translation_cache: TTLCache[dict[str, str]] = TTLCache(
            ttl_seconds=max(self.settings.query_ttl_minutes, 60) * 60.0,
            max_entries=128,
        )
        self._alias_cache: TTLCache[tuple[list[str], list[str]]] = TTLCache(
            ttl_seconds=max(self.settings.query_ttl_minutes, 60) * 60.0,
            max_entries=128,
        )

    @staticmethod
    def _usage_text() -> str:
        return (
            f"{PLUGIN_NAME}\n"
            "/gal  查看本插件指令说明\n"
            "/gal作品 <作品名>  模糊查询 Galgame 作品详情、宣传图及主要角色立绘（聊天记录）\n"
            "/gal角色 <角色名>  模糊查询 Galgame 角色介绍、关联作品及立绘（单角色直接图文，多角色合并聊天记录）\n"
            "/gal会社 <会社名>  模糊查询制作会社介绍及相关作品封面（聊天记录，别名 /gal社团）\n"
            "也兼容空格写法：/gal 作品 <名称>、/gal 角色 <名称>、/gal 会社 <名称>\n"
            "示例：/gal作品 千恋万花、/gal角色 古河渚、/gal会社 柚子社"
        )

    @filter.command("gal", alias={"galgame"})
    async def gal_help(self, event: AstrMessageEvent):
        """查看本插件相关指令说明；若附带 作品/角色/会社 子词则自动路由。"""
        body = command_body(event)
        if not body:
            yield event.plain_result(self._usage_text())
            return

        parsed = parse_gal_command(body)
        if parsed.scope in (SCOPE_WORK, SCOPE_CHARACTER, SCOPE_STUDIO) and parsed.keyword:
            async for reply in self._execute_lookup(event, parsed.scope, parsed.keyword):
                yield reply
            return

        yield event.plain_result(
            f"请指定具体查询指令，例如：/gal作品 {body}\n\n{self._usage_text()}"
        )

    @filter.command("gal作品", alias={"gal游戏"})
    async def gal_work(self, event: AstrMessageEvent):
        """按作品名称模糊查询 Galgame 作品信息、宣传图及主要角色立绘。"""
        keyword = command_body(event)
        if not keyword or len(keyword) > 100:
            yield event.plain_result("用法：/gal作品 <作品名称>，例如：/gal作品 千恋万花")
            return
        async for reply in self._execute_lookup(event, SCOPE_WORK, keyword):
            yield reply

    @filter.command("gal角色", alias={"gal人物"})
    async def gal_character(self, event: AstrMessageEvent):
        """按角色名称模糊查询 Galgame 角色介绍、关联作品及立绘。"""
        keyword = command_body(event)
        if not keyword or len(keyword) > 100:
            yield event.plain_result("用法：/gal角色 <角色名称>，例如：/gal角色 古河渚")
            return
        async for reply in self._execute_lookup(event, SCOPE_CHARACTER, keyword):
            yield reply

    @filter.command("gal会社", alias={"gal社团"})
    async def gal_studio(self, event: AstrMessageEvent):
        """按制作会社/社团名称模糊查询会社介绍及相关作品封面。"""
        keyword = command_body(event)
        if not keyword or len(keyword) > 100:
            yield event.plain_result("用法：/gal会社 <会社名称>，例如：/gal会社 柚子社")
            return
        async for reply in self._execute_lookup(event, SCOPE_STUDIO, keyword):
            yield reply

    @staticmethod
    def _not_found_text(scope: str, keyword: str) -> str:
        if scope == SCOPE_WORK:
            return f"未找到与「{keyword}」匹配的 Galgame 作品，可以换用原名或常用译名再试。"
        if scope == SCOPE_CHARACTER:
            return (
                f"未找到与「{keyword}」匹配的 Galgame 角色（仅检索关联 Galgame 作品的角色），"
                "可以换用原名或常见译名再试。"
            )
        if scope == SCOPE_STUDIO:
            return f"未找到与「{keyword}」匹配的 Galgame 制作会社，可以换用原名或英文名再试。"
        return f"未找到与「{keyword}」匹配的 Galgame 资料。"

    async def _execute_lookup(
        self, event: AstrMessageEvent, scope: str, keyword: str
    ):
        cleaned = keyword.strip()
        if not cleaned or len(cleaned) > 100:
            yield event.plain_result(self._usage_text())
            return

        if self._query_slots.locked():
            yield event.plain_result("Galgame 查询繁忙，请稍后再试。")
            return

        parsed = ParsedQuery(scope=scope, keyword=cleaned)
        resolver = (
            (lambda sc, kw: self._resolve_query_aliases(event, sc, kw))
            if self.settings.enable_llm_translate
            else None
        )
        async with self._query_slots:
            try:
                result = await self.aggregator.lookup(parsed, alias_resolver=resolver)
            except SourceError as exc:
                logger.warning(f"{PLUGIN_NAME}查询上游失败（{scope}:{cleaned}）：{exc}")
                yield event.plain_result(
                    "暂时无法连接 Galgame 数据库，请稍后再试或检查插件数据源与代理配置。"
                )
                return
            except Exception as exc:
                logger.exception(f"{PLUGIN_NAME}查询发生未预期异常（{scope}:{cleaned}）：{exc}")
                yield event.plain_result("Galgame 查询过程出现异常，请稍后再试。")
                return

            if result is None:
                yield event.plain_result(self._not_found_text(scope, cleaned))
                return

            if self.settings.enable_llm_translate:
                result = await self._translate_result_if_needed(event, result)

            if result.match_type == MATCH_CHARACTER_PROFILE:
                profiles = result.characters or (
                    (result.character,) if result.character is not None else ()
                )
                if profiles:
                    async for reply in self._send_character_profiles(
                        event, profiles, keyword=cleaned
                    ):
                        yield reply
                    return

            if result.match_type == MATCH_STUDIO_LIST and result.studio is not None:
                async for reply in self._send_studio_list(event, result.studio):
                    yield reply
                return

            if result.work is None:
                yield event.plain_result(self._not_found_text(scope, cleaned))
                return

            async for reply in self._send_work_result(event, result):
                yield reply

    async def _call_astrbot_llm(
        self,
        event: AstrMessageEvent,
        system_prompt: str,
        user_prompt: str,
        *,
        timeout: float = _TRANSLATE_TIMEOUT_SECONDS,
        purpose: str = "翻译",
    ) -> str:
        umo = getattr(event, "unified_msg_origin", None)

        # 优先使用 AstrBot v4 推荐接口：get_current_chat_provider_id + llm_generate
        get_pid = getattr(self.context, "get_current_chat_provider_id", None)
        llm_generate = getattr(self.context, "llm_generate", None)
        invoked_v4_api = False
        if callable(get_pid) and callable(llm_generate):
            provider_id = None
            try:
                provider_id = await get_pid(umo=umo)
            except Exception as exc:
                logger.warning(f"{PLUGIN_NAME}获取当前对话模型失败：{exc}")
            if provider_id:
                invoked_v4_api = True
                try:
                    resp = await asyncio.wait_for(
                        llm_generate(
                            chat_provider_id=provider_id,
                            prompt=user_prompt,
                            system_prompt=system_prompt,
                        ),
                        timeout=timeout,
                    )
                    text = _extract_llm_text(resp)
                    if text:
                        return text
                except TypeError:
                    try:
                        resp = await asyncio.wait_for(
                            llm_generate(
                                chat_provider_id=provider_id,
                                prompt=f"{system_prompt}\n\n{user_prompt}",
                            ),
                            timeout=timeout,
                        )
                        text = _extract_llm_text(resp)
                        if text:
                            return text
                    except Exception as exc:
                        logger.warning(f"{PLUGIN_NAME}调用 llm_generate {purpose}失败：{exc}")
                except Exception as exc:
                    logger.warning(f"{PLUGIN_NAME}调用 llm_generate {purpose}失败：{exc}")

        # 仅在旧版 AstrBot 未提供 llm_generate / provider_id 时回退到 text_chat，避免对已限流(429)模型重复请求
        if invoked_v4_api:
            return ""

        provider = None
        get_prov_async = getattr(self.context, "get_using_provider_async", None)
        if callable(get_prov_async):
            try:
                provider = await get_prov_async(umo=umo)
            except Exception:
                provider = None
        if provider is None:
            get_prov = getattr(self.context, "get_using_provider", None)
            if callable(get_prov):
                try:
                    provider = get_prov(umo=umo)
                except TypeError:
                    try:
                        provider = get_prov()
                    except Exception:
                        provider = None
                except Exception:
                    provider = None

        text_chat = getattr(provider, "text_chat", None)
        if callable(text_chat):
            try:
                resp = await asyncio.wait_for(
                    text_chat(prompt=user_prompt, system_prompt=system_prompt),
                    timeout=timeout,
                )
                return _extract_llm_text(resp)
            except Exception as exc:
                logger.warning(f"{PLUGIN_NAME}调用 text_chat {purpose}失败：{exc}")

        return ""

    async def _resolve_query_aliases(
        self, event: AstrMessageEvent, scope: str, keyword: str
    ) -> tuple[list[str], list[str]]:
        """借助大模型将中文角色名/外号/作品简称转为日文原名、罗马音与代表作品线索，用于回查真实数据库。"""
        cache_key = f"{scope}|{normalize_for_match(keyword)}"
        cached = self._alias_cache.get(cache_key)
        if cached is not None:
            return cached

        if scope == SCOPE_CHARACTER:
            system_prompt = (
                "你是一位熟悉 Galgame（视觉小说）数据库（VNDB/月幕/Bangumi）的专家。"
                "用户输入中文 Galgame 角色名或常用外号时，请先确定其所属代表作品，再给出精确的日文原名与罗马音，输出严格 JSON："
                '{"works": ["代表作品中文名或原名"], "names": ["角色日文原名(精确的假名或日文汉字)", "英文或罗马音名"]}。\n'
                "示例1：输入「幼刀」-> "
                '{"works": ["千恋＊万花", "Senren * Banka"], "names": ["ムラサメ", "Murasame"]}\n'
                "示例2：输入「亚托莉」-> "
                '{"works": ["ATRI -My Dear Moments-"], "names": ["アトリ", "ATRI"]}\n'
                "严格要求：必须准确核对假名拼写，切勿把形近音近词混淆；"
                "若它不是已知 Galgame 角色或不确定原名，返回 {\"works\": [], \"names\": []}。只输出合法 JSON。"
            )
            user_prompt = f"中文角色名/外号：{keyword}"
        elif scope == SCOPE_STUDIO:
            system_prompt = (
                "你熟悉日本与中文 Galgame 制作会社/社团。用户输入中文社团名或昵称时，"
                '请输出严格 JSON：{"works": [], "names": ["社团日文原名", "英文名"]}。'
                "若不认识，返回 {\"works\": [], \"names\": []}。只输出 JSON。"
            )
            user_prompt = f"制作会社名：{keyword}"
        else:
            system_prompt = (
                "你熟悉 Galgame（视觉小说）作品译名与外号（如「罚抄」=Rewrite）。"
                '请输出严格 JSON：{"works": [], "names": ["作品日文原名", "英文/官方名"]}。'
                "若不认识，返回 {\"works\": [], \"names\": []}。只输出 JSON。"
            )
            user_prompt = f"作品名称/外号：{keyword}"

        raw_reply = await self._call_astrbot_llm(
            event,
            system_prompt,
            user_prompt,
            timeout=_ALIAS_TIMEOUT_SECONDS,
            purpose="别名解析",
        )
        parsed_obj = _parse_json_object(raw_reply)
        if not parsed_obj:
            return [], []

        raw_names = parsed_obj.get("names")
        raw_works = parsed_obj.get("works")
        names = (
            [str(x).strip() for x in raw_names if isinstance(x, str) and x.strip()][:3]
            if isinstance(raw_names, list)
            else []
        )
        works = (
            [str(x).strip() for x in raw_works if isinstance(x, str) and x.strip()][:2]
            if isinstance(raw_works, list)
            else []
        )
        result = (names, works)
        if names or works:
            self._alias_cache.set(cache_key, result)
        return result

    async def _translate_result_if_needed(
        self, event: AstrMessageEvent, result: LookupResult
    ) -> LookupResult:
        """将英文/日文简介、角色介绍或会社介绍合并为单次 JSON 请求翻译为简体中文。"""
        to_translate: dict[str, str] = {}
        context_title = ""

        if result.work is not None:
            work = result.work
            context_title = work.title
            if work.summary and needs_chinese_translation(work.summary):
                to_translate["summary"] = truncate_text(work.summary, 1400)
            for idx, char in enumerate(work.characters):
                if char.description and needs_chinese_translation(char.description):
                    to_translate[f"c{idx}"] = truncate_text(char.description, 700)

        char_profiles = result.characters or (
            (result.character,) if result.character is not None else ()
        )
        if char_profiles:
            context_title = " / ".join(p.name for p in char_profiles[:3] if p.name)
            if len(char_profiles) == 1:
                if char_profiles[0].description and needs_chinese_translation(
                    char_profiles[0].description
                ):
                    to_translate["char_desc"] = truncate_text(
                        char_profiles[0].description, 900
                    )
            else:
                for idx, prof in enumerate(char_profiles):
                    if prof.description and needs_chinese_translation(prof.description):
                        to_translate[f"p{idx}"] = truncate_text(prof.description, 800)

        if result.studio is not None and result.match_type == MATCH_STUDIO_LIST:
            context_title = result.studio.name
            if result.studio.description and needs_chinese_translation(
                result.studio.description
            ):
                to_translate["studio_desc"] = truncate_text(
                    result.studio.description, 900
                )

        if not to_translate:
            return result

        payload_str = json.dumps(to_translate, ensure_ascii=False, sort_keys=True)
        cache_key = hashlib.sha256(payload_str.encode("utf-8")).hexdigest()
        translated = self._translation_cache.get(cache_key)

        if translated is None:
            system_prompt = (
                "你是一位熟悉 Galgame（视觉小说）文化的专业中日英翻译。"
                "请将输入的 JSON 对象中所有字符串值翻译为自然流畅、简明准确的简体中文。"
                "要求：保留原 JSON 的全部键名；角色名、社团名和作品专有名词尽量使用中文圈通用译名；"
                "不要添加任何额外解释或剧透；只输出合法的 JSON 对象。"
            )
            user_prompt = (
                f"当前参考对象：{context_title}\n"
                f"请翻译以下 JSON 字段值：\n{payload_str}"
            )
            raw_reply = await self._call_astrbot_llm(event, system_prompt, user_prompt)
            parsed_obj = _parse_json_object(raw_reply)
            if not parsed_obj:
                return result
            translated = {
                k: str(v).strip()
                for k, v in parsed_obj.items()
                if k in to_translate and isinstance(v, str) and v.strip()
            }
            if translated:
                self._translation_cache.set(cache_key, translated)

        if not translated:
            return result

        new_work = result.work
        if new_work is not None:
            new_summary = translated.get("summary") or new_work.summary
            new_chars = tuple(
                replace(
                    char,
                    description=translated.get(f"c{idx}") or char.description,
                )
                for idx, char in enumerate(new_work.characters)
            )
            new_work = replace(new_work, summary=new_summary, characters=new_chars)

        new_character = result.character
        new_characters = result.characters
        if char_profiles:
            if len(char_profiles) == 1:
                updated_first = (
                    replace(char_profiles[0], description=translated["char_desc"])
                    if "char_desc" in translated
                    else char_profiles[0]
                )
                new_character = updated_first
                if result.characters:
                    new_characters = (updated_first,)
            else:
                updated_profiles = tuple(
                    replace(prof, description=translated.get(f"p{idx}") or prof.description)
                    for idx, prof in enumerate(char_profiles)
                )
                new_characters = updated_profiles
                new_character = updated_profiles[0]

        new_studio = result.studio
        if new_studio is not None and "studio_desc" in translated:
            new_studio = replace(new_studio, description=translated["studio_desc"])

        return replace(
            result,
            work=new_work,
            character=new_character,
            characters=new_characters,
            studio=new_studio,
        )

    def _format_work_header(self, result: LookupResult) -> str:
        assert result.work is not None
        work = result.work
        lines: list[str] = [f"《{work.title}》"]

        if (
            work.original_title
            and normalize_for_match(work.original_title)
            != normalize_for_match(work.title)
        ):
            lines.append(f"原名：{work.original_title}")

        if work.developer:
            dev_line = work.developer
            if (
                work.developer_original
                and normalize_for_match(work.developer_original)
                != normalize_for_match(work.developer)
            ):
                dev_line = f"{work.developer}（{work.developer_original}）"
            lines.append(f"制作会社：{dev_line}")

        if work.release_date:
            lines.append(f"发售日期：{work.release_date}")

        if work.rating is not None:
            vote_str = f"（{work.vote_count} 人评分）" if work.vote_count > 0 else ""
            lines.append(f"评分：{work.rating:.1f} / 10{vote_str}")

        if work.tags:
            lines.append(f"标签：{' / '.join(work.tags)}")

        lines.append("")
        summary = truncate_text(work.summary, self.settings.max_summary_length)
        lines.append("【剧情简介】")
        lines.append(summary or "暂无剧情简介。")

        if self.settings.include_source_link and work.source_urls:
            link_parts = [f"{name} {url}" for name, url in work.source_urls]
            lines.append("")
            lines.append("数据来源：" + " | ".join(link_parts))
        elif work.sources:
            lines.append("")
            lines.append("数据来源：" + " / ".join(work.sources))

        return "\n".join(lines)

    def _format_character_text(
        self, char: GalgameCharacter, *, nsfw_filtered: bool = False
    ) -> str:
        role_prefix = f"【{char.role}】" if char.role else "【角色】"
        lines: list[str] = [f"{role_prefix}{char.name}"]
        if (
            char.original_name
            and normalize_for_match(char.original_name)
            != normalize_for_match(char.name)
        ):
            lines.append(f"原名：{char.original_name}")
        if char.cv:
            lines.append(f"配音：{char.cv}")

        bio = truncate_text(char.description, self.settings.max_character_bio_length)
        lines.append("")
        lines.append(bio or "暂无角色介绍。")

        if nsfw_filtered:
            lines.append("（角色立绘已按安全设置过滤）")

        return "\n".join(lines)

    def _format_character_profile_text(
        self, profile: CharacterProfile, *, nsfw_filtered: bool = False
    ) -> str:
        lines: list[str] = [f"【角色】{profile.name}"]
        if (
            profile.original_name
            and normalize_for_match(profile.original_name)
            != normalize_for_match(profile.name)
        ):
            lines.append(f"原名：{profile.original_name}")
        if profile.cv:
            lines.append(f"配音：{profile.cv}")

        attrs = [item for item in (profile.gender, profile.birthday, profile.height) if item]
        if attrs:
            lines.append(f"基础属性：{' / '.join(attrs)}")

        if profile.appearances:
            lines.append("")
            lines.append("【关联作品】")
            for app in profile.appearances[: self.settings.character_max_works]:
                year = app.release_date[:4] if len(app.release_date) >= 4 else ""
                meta = [p for p in (year, app.role) if p]
                suffix = f"（{' · '.join(meta)}）" if meta else ""
                lines.append(f"· 《{app.title}》{suffix}")

        bio = truncate_text(profile.description, self.settings.max_character_bio_length)
        lines.append("")
        lines.append("【角色介绍】")
        lines.append(bio or "暂无角色介绍。")

        if nsfw_filtered:
            lines.append("（角色立绘已按安全设置过滤）")

        if self.settings.include_source_link and profile.source_urls:
            link_parts = [f"{name} {url}" for name, url in profile.source_urls]
            lines.append("")
            lines.append("数据来源：" + " | ".join(link_parts))
        elif profile.sources:
            lines.append("")
            lines.append("数据来源：" + " / ".join(profile.sources))

        return "\n".join(lines)

    async def _send_character_profile(
        self, event: AstrMessageEvent, profile: CharacterProfile
    ):
        """/gal角色 单角色命中：直接以单条图文消息返回角色介绍、关联作品及立绘。"""
        nsfw_filtered = bool(
            self.settings.include_character_images
            and self.settings.filter_nsfw_images
            and profile.is_nsfw_image
            and profile.image_url
        )
        img_bytes: Optional[bytes] = None
        if (
            self.settings.include_character_images
            and not nsfw_filtered
            and profile.image_url
        ):
            img_bytes = await self.aggregator.download_image(profile.image_url)

        text = self._format_character_profile_text(
            profile, nsfw_filtered=nsfw_filtered
        )
        chain: list[Any] = [Plain(text)]
        if img_bytes is not None:
            chain.append(Image.fromBytes(img_bytes))
        yield event.chain_result(chain)

    async def _send_character_profiles(
        self,
        event: AstrMessageEvent,
        profiles: tuple[CharacterProfile, ...],
        *,
        keyword: str = "",
    ):
        """/gal角色：单角色直接发单条图文；多角色合并为一条 QQ 聊天记录（或优雅降级）。"""
        if len(profiles) == 1:
            async for reply in self._send_character_profile(event, profiles[0]):
                yield reply
            return

        # 并发下载各位角色的立绘并遵守 NSFW 过滤开关
        plan: list[tuple[CharacterProfile, str, bool]] = []
        for prof in profiles:
            nsfw_filtered = bool(
                self.settings.include_character_images
                and self.settings.filter_nsfw_images
                and prof.is_nsfw_image
                and prof.image_url
            )
            img_url = (
                prof.image_url
                if self.settings.include_character_images and not nsfw_filtered
                else ""
            )
            plan.append((prof, img_url, nsfw_filtered))

        sem = asyncio.Semaphore(4)

        async def _guarded_download(url: str) -> Optional[bytes]:
            if not url:
                return None
            async with sem:
                return await self.aggregator.download_image(url)

        downloaded = await asyncio.gather(*(_guarded_download(url) for _, url, _ in plan))
        items = [
            (prof, img_bytes, nsfw_filtered)
            for (prof, _, nsfw_filtered), img_bytes in zip(plan, downloaded)
        ]

        use_forward = (
            self.settings.qq_forward and event.get_platform_name() == "aiocqhttp"
        )
        self_id = str(event.get_self_id() or "10000")

        if use_forward:
            title_kw = f"与「{keyword}」相关的 " if keyword else ""
            header_lines = [
                f"【角色检索】共匹配到 {len(items)} 位{title_kw}Galgame 角色（按匹配度与热度排序）"
            ]
            for idx, (prof, _, _) in enumerate(items, start=1):
                top_work = f" — 《{prof.appearances[0].title}》" if prof.appearances else ""
                header_lines.append(f"{idx}. {prof.name}{top_work}")
            nodes: list[Node] = [
                Node(uin=self_id, name=PLUGIN_NAME, content=[Plain("\n".join(header_lines))])
            ]

            for prof, img_bytes, nsfw_filtered in items:
                text = self._format_character_profile_text(
                    prof, nsfw_filtered=nsfw_filtered
                )
                content: list[Any] = [Plain(text)]
                if img_bytes is not None:
                    content.append(Image.fromBytes(img_bytes))
                sender_name = (
                    prof.name[:24]
                    if self.settings.use_character_name_as_sender
                    else PLUGIN_NAME
                )
                nodes.append(Node(uin=self_id, name=sender_name, content=content))

            try:
                await event.send(MessageChain([Nodes(nodes)]))
                return
            except Exception as exc:
                logger.warning(
                    f"{PLUGIN_NAME} QQ 合并转发发送失败（多角色），将降级为普通消息：{exc}"
                )

        # 降级方案：返回第 1 位最匹配角色的完整图文卡片，末尾附其余匹配角色的简要清单
        first_prof, first_img, first_nsfw = items[0]
        first_text = self._format_character_profile_text(
            first_prof, nsfw_filtered=first_nsfw
        )
        extra_lines = ["", "【其他匹配角色】"]
        for prof, _, _ in items[1:]:
            work_part = f"（《{prof.appearances[0].title}》）" if prof.appearances else ""
            extra_lines.append(f"· {prof.name}{work_part}")
        chain: list[Any] = [Plain(first_text + "\n" + "\n".join(extra_lines))]
        if first_img is not None:
            chain.append(Image.fromBytes(first_img))
        yield event.chain_result(chain)

    async def _download_work_images(
        self, work: GalgameWork
    ) -> tuple[Optional[bytes], bool, list[tuple[GalgameCharacter, Optional[bytes], bool]]]:
        """并发下载宣传图与各主要角色立绘，并遵守 NSFW 过滤开关。"""
        cover_filtered = bool(
            self.settings.include_cover_image
            and self.settings.filter_nsfw_images
            and work.cover_is_nsfw
            and work.cover_url
        )
        cover_url = (
            work.cover_url
            if self.settings.include_cover_image and not cover_filtered
            else ""
        )

        char_plan: list[tuple[GalgameCharacter, str, bool]] = []
        for char in work.characters[: self.settings.max_characters]:
            c_filtered = bool(
                self.settings.include_character_images
                and self.settings.filter_nsfw_images
                and char.is_nsfw_image
                and char.image_url
            )
            c_url = (
                char.image_url
                if self.settings.include_character_images and not c_filtered
                else ""
            )
            char_plan.append((char, c_url, c_filtered))

        sem = asyncio.Semaphore(4)

        async def _guarded_download(url: str) -> Optional[bytes]:
            if not url:
                return None
            async with sem:
                return await self.aggregator.download_image(url)

        tasks = [_guarded_download(cover_url)] + [
            _guarded_download(c_url) for _, c_url, _ in char_plan
        ]
        downloaded = await asyncio.gather(*tasks)
        cover_bytes = downloaded[0]
        char_results = [
            (char, img_bytes, c_filtered)
            for (char, _, c_filtered), img_bytes in zip(char_plan, downloaded[1:])
        ]
        return cover_bytes, cover_filtered, char_results

    async def _send_work_result(self, event: AstrMessageEvent, result: LookupResult):
        assert result.work is not None
        work = result.work
        header_text = self._format_work_header(result)
        cover_bytes, cover_filtered, char_items = await self._download_work_images(work)

        use_forward = (
            self.settings.qq_forward and event.get_platform_name() == "aiocqhttp"
        )
        self_id = str(event.get_self_id() or "10000")

        if use_forward:
            nodes: list[Node] = [
                Node(uin=self_id, name=PLUGIN_NAME, content=[Plain(header_text)])
            ]

            if cover_bytes is not None:
                nodes.append(
                    Node(
                        uin=self_id,
                        name=work.title[:24] or PLUGIN_NAME,
                        content=[
                            Plain(f"【作品宣传图】{work.title}"),
                            Image.fromBytes(cover_bytes),
                        ],
                    )
                )
            elif cover_filtered:
                nodes.append(
                    Node(
                        uin=self_id,
                        name=PLUGIN_NAME,
                        content=[
                            Plain(f"【作品宣传图】{work.title}（已按安全设置过滤敏感封面图）")
                        ],
                    )
                )

            for char, img_bytes, c_filtered in char_items:
                c_text = self._format_character_text(char, nsfw_filtered=c_filtered)
                c_content: list[Any] = [Plain(c_text)]
                if img_bytes is not None:
                    c_content.append(Image.fromBytes(img_bytes))
                sender_name = (
                    char.name[:24]
                    if self.settings.use_character_name_as_sender
                    else PLUGIN_NAME
                )
                nodes.append(Node(uin=self_id, name=sender_name, content=c_content))

            try:
                await event.send(MessageChain([Nodes(nodes)]))
                return
            except Exception as exc:
                logger.warning(f"{PLUGIN_NAME} QQ 合并转发发送失败，将降级为普通消息：{exc}")

        # 非 QQ 平台、关闭合并转发，或合并转发失败时的降级图文回复
        chain: list[Any] = [Plain(header_text)]
        if cover_bytes is not None:
            chain.append(Image.fromBytes(cover_bytes))
        if char_items:
            char_lines = ["\n\n【主要角色】"]
            for char, _, c_filtered in char_items:
                cv_part = f"（CV：{char.cv}）" if char.cv else ""
                brief = truncate_text(char.description, 80)
                if brief:
                    char_lines.append(f"· {char.name}{cv_part}：{brief}")
                else:
                    char_lines.append(f"· {char.name}{cv_part}")
                if c_filtered:
                    char_lines[-1] += " [立绘已过滤]"
            chain.append(Plain("\n".join(char_lines)))
        yield event.chain_result(chain)

    async def _send_studio_list(self, event: AstrMessageEvent, studio: StudioInfo):
        """/gal会社：聊天记录第 1 条为会社介绍，后续一个相关作品一条消息（不含简介，附封面）。"""
        works = list(studio.works[: self.settings.studio_max_works])
        sort_label = (
            "按发售日期排序"
            if self.settings.studio_work_sort == "latest"
            else "按评分/热度排序"
        )

        lines: list[str] = [f"【制作会社】{studio.name}"]
        if (
            studio.original_name
            and normalize_for_match(studio.original_name)
            != normalize_for_match(studio.name)
        ):
            lines.append(f"原名：{studio.original_name}")
        if works:
            lines.append(f"相关作品：展示 {len(works)} 部（{sort_label}）")

        lines.append("")
        lines.append("【会社介绍】")
        desc = truncate_text(studio.description, self.settings.max_summary_length)
        lines.append(desc or "暂无会社介绍。")

        if self.settings.include_source_link:
            if studio.source_urls:
                link_parts = [f"{name} {url}" for name, url in studio.source_urls]
                lines.append("")
                lines.append("数据来源：" + " | ".join(link_parts))
            elif studio.source_url:
                lines.append("")
                lines.append(f"数据来源：{studio.source} {studio.source_url}")
        elif studio.sources:
            lines.append("")
            lines.append("数据来源：" + " / ".join(studio.sources))

        header_text = "\n".join(lines)

        sem = asyncio.Semaphore(4)

        async def _dl(item: RelatedWork) -> tuple[RelatedWork, Optional[bytes], bool]:
            filtered = bool(
                self.settings.include_cover_image
                and self.settings.filter_nsfw_images
                and item.is_nsfw_image
                and item.cover_url
            )
            if not self.settings.include_cover_image or filtered or not item.cover_url:
                return item, None, filtered
            async with sem:
                return item, await self.aggregator.download_image(item.cover_url), False

        work_items = await asyncio.gather(*(_dl(w) for w in works))

        use_forward = (
            self.settings.qq_forward and event.get_platform_name() == "aiocqhttp"
        )
        self_id = str(event.get_self_id() or "10000")

        if use_forward:
            nodes = [Node(uin=self_id, name=PLUGIN_NAME, content=[Plain(header_text)])]
            for idx, (item, img_bytes, filtered) in enumerate(work_items, start=1):
                w_lines = [f"{idx}. 《{item.title}》"]
                if (
                    item.original_title
                    and normalize_for_match(item.original_title)
                    != normalize_for_match(item.title)
                ):
                    w_lines.append(f"原名：{item.original_title}")
                meta = []
                if item.release_date:
                    meta.append(f"发售日期：{item.release_date}")
                if item.rating is not None:
                    meta.append(f"评分：{item.rating:.1f} / 10")
                if meta:
                    w_lines.append(" | ".join(meta))
                if self.settings.include_source_link and item.source_url:
                    w_lines.append(item.source_url)
                if filtered:
                    w_lines.append("（作品封面已按安全设置过滤）")
                content: list[Any] = [Plain("\n".join(w_lines))]
                if img_bytes is not None:
                    content.append(Image.fromBytes(img_bytes))
                nodes.append(
                    Node(uin=self_id, name=studio.name[:24] or PLUGIN_NAME, content=content)
                )

            try:
                await event.send(MessageChain([Nodes(nodes)]))
                return
            except Exception as exc:
                logger.warning(f"{PLUGIN_NAME}会社作品列表 QQ 合并转发失败，将降级发送：{exc}")

        fallback_lines = [header_text]
        if works:
            fallback_lines.append("\n【相关作品】")
            for idx, item in enumerate(works, start=1):
                year = item.release_date[:4] if len(item.release_date) >= 4 else ""
                rating = f" · {item.rating:.1f}分" if item.rating is not None else ""
                fallback_lines.append(
                    f"{idx}. 《{item.title}》" + (f"（{year}）" if year else "") + rating
                )
        yield event.plain_result("\n".join(fallback_lines))

    async def terminate(self):
        self._translation_cache.clear()
        self._alias_cache.clear()
        await self.aggregator.close()
