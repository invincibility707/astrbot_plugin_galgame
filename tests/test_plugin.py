from __future__ import annotations

import json
import sys
import types
import unittest
from pathlib import Path
from unittest.mock import AsyncMock

PLUGIN_ROOT = Path(__file__).resolve().parents[1]
PARENT_DIR = PLUGIN_ROOT.parent
if str(PARENT_DIR) not in sys.path:
    sys.path.insert(0, str(PARENT_DIR))


def _install_astrbot_stubs() -> None:
    """在离线单元测试环境中提供轻量 AstrBot API 桩模块。"""
    if "astrbot.api.star" in sys.modules:
        return

    astrbot_mod = types.ModuleType("astrbot")
    api_mod = types.ModuleType("astrbot.api")
    event_mod = types.ModuleType("astrbot.api.event")
    comp_mod = types.ModuleType("astrbot.api.message_components")
    star_mod = types.ModuleType("astrbot.api.star")

    class _Logger:
        def info(self, *args, **kwargs):
            pass

        def warning(self, *args, **kwargs):
            pass

        def exception(self, *args, **kwargs):
            pass

    class AstrBotConfig(dict):
        pass

    class Plain:
        def __init__(self, text: str):
            self.text = text

    class Image:
        def __init__(self, data: bytes):
            self.data = data

        @classmethod
        def fromBytes(cls, data: bytes):
            return cls(data)

    class Node:
        def __init__(self, uin: str, name: str, content: list):
            self.uin = uin
            self.name = name
            self.content = content

    class Nodes:
        def __init__(self, nodes: list):
            self.nodes = nodes

    class MessageChain:
        def __init__(self, chain: list):
            self.chain = chain

    class _Filter:
        @staticmethod
        def command(name: str, alias=None):
            def _decorator(fn):
                fn._command_name = name
                fn._command_alias = alias
                return fn

            return _decorator

    class AstrMessageEvent:
        def __init__(
            self,
            message: str,
            platform: str = "aiocqhttp",
            self_id: str = "123456",
            umo: str = "aiocqhttp:GroupMessage:999",
        ):
            self._message = message
            self._platform = platform
            self._self_id = self_id
            self.unified_msg_origin = umo
            self.sent_chains: list[MessageChain] = []
            self.fail_send = False

        def get_message_str(self) -> str:
            return self._message

        def get_platform_name(self) -> str:
            return self._platform

        def get_self_id(self) -> str:
            return self._self_id

        def plain_result(self, text: str):
            return ("plain", text)

        def chain_result(self, chain: list):
            return ("chain", chain)

        async def send(self, chain: MessageChain):
            if self.fail_send:
                raise RuntimeError("forward send failed")
            self.sent_chains.append(chain)

    class Context:
        def __init__(self, llm_reply: str = ""):
            self._llm_reply = llm_reply
            self.llm_calls = 0

        async def get_current_chat_provider_id(self, umo=None):
            return "mock_provider" if self._llm_reply else None

        async def llm_generate(
            self, chat_provider_id: str, prompt: str, system_prompt: str = ""
        ):
            self.llm_calls += 1
            return types.SimpleNamespace(completion_text=self._llm_reply)

    class Star:
        def __init__(self, context: Context):
            self.context = context

    api_mod.AstrBotConfig = AstrBotConfig
    api_mod.logger = _Logger()
    event_mod.AstrMessageEvent = AstrMessageEvent
    event_mod.MessageChain = MessageChain
    event_mod.filter = _Filter
    comp_mod.Image = Image
    comp_mod.Node = Node
    comp_mod.Nodes = Nodes
    comp_mod.Plain = Plain
    star_mod.Context = Context
    star_mod.Star = Star

    sys.modules["astrbot"] = astrbot_mod
    sys.modules["astrbot.api"] = api_mod
    sys.modules["astrbot.api.event"] = event_mod
    sys.modules["astrbot.api.message_components"] = comp_mod
    sys.modules["astrbot.api.star"] = star_mod


_install_astrbot_stubs()

from astrbot.api.event import AstrMessageEvent  # noqa: E402
from astrbot.api.message_components import Image, Nodes, Plain  # noqa: E402
from astrbot.api.star import Context  # noqa: E402
from astrbot_plugin_galgame.aggregator import (  # noqa: E402
    GalgameAggregator,
    _Candidate,
    _merge_work_chinese,
    _supplement_missing_characters,
)
from astrbot_plugin_galgame.bangumi_client import BangumiClient  # noqa: E402
from astrbot_plugin_galgame.cache import ImageCache, TTLCache  # noqa: E402
from astrbot_plugin_galgame.main import JimiGalgamePlugin, _parse_json_object  # noqa: E402
from astrbot_plugin_galgame.matching import fuzzy_score, parse_gal_command  # noqa: E402
from astrbot_plugin_galgame.models import (  # noqa: E402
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
    RelatedWork,
    SourceError,
    StudioInfo,
)
from astrbot_plugin_galgame.settings import Settings  # noqa: E402
from astrbot_plugin_galgame.text_utils import (  # noqa: E402
    clean_vndb_markup,
    needs_chinese_translation,
    normalize_for_match,
    truncate_text,
)
from astrbot_plugin_galgame.vndb_client import VndbCharacterHit, VndbClient  # noqa: E402
from astrbot_plugin_galgame.ymgal_client import YmgalClient, YmgalSearchHit  # noqa: E402


class TestTextAndMatching(unittest.TestCase):
    def test_normalize_handles_punctuation_and_kanji_folding(self):
        self.assertEqual(
            normalize_for_match("千恋万花"),
            normalize_for_match("千恋＊万花"),
        )
        self.assertEqual(
            normalize_for_match("牧濑红莉栖"),
            normalize_for_match("牧瀬紅莉栖"),
        )
        self.assertEqual(
            normalize_for_match("常陆茉子"),
            normalize_for_match("常陸 茉子"),
        )

    def test_parse_gal_command_scopes(self):
        self.assertEqual(parse_gal_command("千恋万花").scope, SCOPE_AUTO)
        self.assertEqual(parse_gal_command("千恋万花").keyword, "千恋万花")

        p_char = parse_gal_command("角色 古河渚")
        self.assertEqual(p_char.scope, SCOPE_CHARACTER)
        self.assertEqual(p_char.keyword, "古河渚")

        p_studio = parse_gal_command("会社 柚子社")
        self.assertEqual(p_studio.scope, SCOPE_STUDIO)
        self.assertEqual(p_studio.keyword, "柚子社")

        p_studio_alias = parse_gal_command("社团：Key")
        self.assertEqual(p_studio_alias.scope, SCOPE_STUDIO)
        self.assertEqual(p_studio_alias.keyword, "Key")

        p_work = parse_gal_command("作品 Steins;Gate 0")
        self.assertEqual(p_work.scope, SCOPE_WORK)
        self.assertEqual(p_work.keyword, "Steins;Gate 0")

    def test_fuzzy_score_ranking(self):
        exact = fuzzy_score("千恋万花", ("千恋＊万花", "Senren * Banka"))
        self.assertEqual(exact, 1.0)
        partial = fuzzy_score("近月少女礼仪", ("近月少女的礼仪",))
        self.assertGreater(partial, 0.70)
        unrelated = fuzzy_score("千恋万花", ("千の祈りのパラドクス",))
        self.assertLess(unrelated, 0.40)

    def test_clean_vndb_markup_spoilers_and_urls(self):
        raw = (
            "Hello [url=https://example.com]World[/url]! "
            "[b]Bold[/b] [spoiler]Secret ending[/spoiler]\n\n[From Official Site]"
        )
        hidden = clean_vndb_markup(raw, hide_spoilers=True)
        self.assertIn("World", hidden)
        self.assertIn("Bold", hidden)
        self.assertNotIn("Secret ending", hidden)
        self.assertIn("已隐藏剧透内容", hidden)
        self.assertNotIn("From Official Site", hidden)

        shown = clean_vndb_markup(raw, hide_spoilers=False)
        self.assertIn("Secret ending", shown)

    def test_language_detection_and_truncation(self):
        self.assertTrue(
            needs_chinese_translation(
                "The village of Hoori lies deep in the middle of the mountains."
            )
        )
        self.assertTrue(
            needs_chinese_translation("穂織という山あいの温泉街を舞台にした物語です。")
        )
        self.assertFalse(
            needs_chinese_translation("穗织是一座位于深山之中的温泉小镇，因神刀丛雨丸而闻名。")
        )
        long_text = "第一句话很长。" + "这是一段测试剧情简介。" * 10
        short = truncate_text(long_text, 40)
        self.assertLessEqual(len(short), 41)
        self.assertTrue(short.endswith("……"))

    def test_parse_json_object_with_markdown_fence(self):
        raw = '好的，翻译如下：\n```json\n{"summary": "中文简介", "c0": "角色介绍"}\n```'
        self.assertEqual(
            _parse_json_object(raw), {"summary": "中文简介", "c0": "角色介绍"}
        )


class TestSettingsAndSchema(unittest.TestCase):
    def test_conf_schema_valid_json_and_defaults(self):
        schema_path = PLUGIN_ROOT / "_conf_schema.json"
        schema = json.loads(schema_path.read_text(encoding="utf-8"))
        self.assertEqual(set(schema.keys()), {"source", "search", "display", "cache"})
        self.assertIn("studio_work_sort", schema["search"]["items"])
        self.assertIn("studio_max_works", schema["search"]["items"])
        self.assertIn("character_max_works", schema["search"]["items"])

        defaults = Settings.from_config({})
        self.assertEqual(defaults.source_strategy, "auto")
        self.assertEqual(defaults.studio_work_sort, "top_rated")
        self.assertEqual(defaults.studio_max_works, 10)
        self.assertEqual(defaults.character_max_works, 5)
        self.assertEqual(defaults.max_characters, 8)
        self.assertTrue(defaults.qq_forward)
        self.assertTrue(defaults.filter_nsfw_images)
        self.assertTrue(defaults.enable_llm_translate)

    def test_settings_clamping_and_legacy_migration(self):
        cfg = {
            "source": {"strategy": "invalid", "request_timeout": 999},
            "search": {
                "studio_query_mode": "latest",
                "studio_max_works": 99,
                "character_max_works": 0,
                "max_characters": 99,
                "max_summary_length": 10,
            },
            "display": {"qq_forward": False, "filter_nsfw_images": False},
            "cache": {"concurrency": 50, "image_max_mib": -5},
        }
        s = Settings.from_config(cfg)
        self.assertEqual(s.source_strategy, "auto")
        self.assertEqual(s.request_timeout, 60)
        self.assertEqual(s.studio_work_sort, "latest")
        self.assertEqual(s.studio_max_works, 20)
        self.assertEqual(s.character_max_works, 1)
        self.assertEqual(s.max_characters, 20)
        self.assertEqual(s.max_summary_length, 100)
        self.assertFalse(s.qq_forward)
        self.assertFalse(s.filter_nsfw_images)
        self.assertEqual(s.concurrency, 8)
        self.assertEqual(s.image_max_mib, 0)


class TestCacheAndMerge(unittest.TestCase):
    def test_ttl_and_image_cache(self):
        c = TTLCache[str](ttl_seconds=60, max_entries=2)
        c.set("a", "1")
        c.set("b", "2")
        self.assertEqual(c.get("a"), "1")
        c.set("c", "3")
        self.assertIsNone(c.get("b"))
        self.assertEqual(c.get("a"), "1")
        self.assertEqual(c.get("c"), "3")

        img_cache = ImageCache(ttl_seconds=60, max_entries=2, max_bytes=10)
        img_cache.put("u1", b"123456")
        img_cache.put("u2", b"abcdef")
        self.assertIsNone(img_cache.get("u1"))
        self.assertEqual(img_cache.get("u2"), b"abcdef")

    def test_merge_vndb_and_chinese_work(self):
        vndb_work = GalgameWork(
            title="千恋＊万花",
            original_title="千恋＊万花",
            developer="ゆずソフト",
            release_date="2016-07-29",
            rating=7.64,
            vote_count=5566,
            summary="The village of Hoori lies deep in the mountains.",
            cover_url="https://t.vndb.org/cover.jpg",
            cover_is_nsfw=False,
            characters=(
                GalgameCharacter(
                    name="朝武 芳乃",
                    original_name="Tomotake Yoshino",
                    role="主要角色",
                    cv="遥そら",
                    description="The shrine princess of Hoori.",
                    image_url="https://t.vndb.org/yoshino.jpg",
                    is_nsfw_image=True,
                ),
            ),
            sources=("VNDB",),
            source_urls=(("VNDB", "https://vndb.org/v19073"),),
        )
        cn_work = GalgameWork(
            title="千恋万花",
            original_title="千恋＊万花",
            developer="柚子社",
            summary="穗织是一座群山环绕的古老温泉乡。",
            characters=(
                GalgameCharacter(
                    name="朝武芳乃",
                    original_name="朝武 芳乃",
                    role="主角",
                    description="建实神社的巫女姬，性格认真却有些笨拙。",
                    image_url="https://store.ymgal.games/yoshino.jpg",
                ),
            ),
            sources=("月幕Galgame",),
            source_urls=(("月幕Galgame", "https://www.ymgal.games/GA123"),),
        )
        merged = _merge_work_chinese(vndb_work, cn_work)
        self.assertEqual(merged.developer, "柚子社")
        self.assertEqual(merged.summary, "穗织是一座群山环绕的古老温泉乡。")
        self.assertEqual(merged.rating, 7.64)
        self.assertEqual(merged.characters[0].name, "朝武芳乃")
        self.assertEqual(merged.characters[0].cv, "遥そら")
        self.assertIn("建实神社", merged.characters[0].description)
        self.assertTrue(merged.characters[0].is_nsfw_image)

    def test_supplement_missing_characters_deduplicates(self):
        ym_work = GalgameWork(
            title="千恋＊万花",
            characters=(
                GalgameCharacter(
                    name="有地将臣",
                    original_name="有地 将臣",
                    role="主角",
                    description="本作男主角。",
                ),
            ),
            sources=("月幕Galgame",),
        )
        vndb_work = GalgameWork(
            title="千恋＊万花",
            characters=(
                GalgameCharacter(name="有地 将臣", original_name="Arichi Masaomi", role="主角"),
                GalgameCharacter(name="朝武 芳乃", original_name="Tomotake Yoshino", role="主要角色"),
                GalgameCharacter(name="常陸 茉子", original_name="Hitachi Mako", role="主要角色"),
            ),
            sources=("VNDB",),
        )
        merged = _supplement_missing_characters(ym_work, vndb_work, max_characters=8)
        self.assertEqual([c.name for c in merged.characters], ["有地将臣", "朝武 芳乃", "常陸 茉子"])

    def test_vndb_single_main_character_relaxes_to_include_side(self):
        rows = [
            {
                "id": "c1",
                "name": "Protagonist",
                "original": "主人公",
                "description": "MC",
                "image": {"url": "https://t.vndb.org/1.jpg", "sexual": 0, "violence": 0},
                "vns": [{"id": "v1", "role": "main", "spoiler": 0}],
            },
            {
                "id": "c2",
                "name": "Heroine A",
                "original": "女主A",
                "description": "A",
                "image": {"url": "https://t.vndb.org/2.jpg", "sexual": 0, "violence": 0},
                "vns": [{"id": "v1", "role": "side", "spoiler": 0}],
            },
        ]
        chars = VndbClient._build_characters(
            "v1",
            rows,
            {},
            hide_spoilers=True,
            main_only=True,
            max_characters=8,
            pinned_char_id=None,
        )
        self.assertEqual(len(chars), 2)

    def test_dimension_arbitration_prefers_studio_for_studio_query(self):
        agg = GalgameAggregator(Settings())
        cands = [
            _Candidate(SCOPE_WORK, "bangumi", 0.55, 100.0, None, "柚子时钟"),
            _Candidate(SCOPE_STUDIO, "vndb", 1.0, 200.0, None, "柚子社"),
        ]
        best = agg._pick_best_candidate(cands, SCOPE_AUTO)
        self.assertIsNotNone(best)
        self.assertEqual(best.dimension, SCOPE_STUDIO)

    def test_character_ranking_prefers_exact_alias_and_higher_popularity(self):
        agg = GalgameAggregator(Settings())
        cands = [
            _Candidate(SCOPE_CHARACTER, "bangumi", 0.92, 1.0, "sonoko", "叢雨園子"),
            _Candidate(SCOPE_CHARACTER, "vndb", 0.92, 3.0, "ayu", "叢雨 あゆ"),
            _Candidate(SCOPE_CHARACTER, "bangumi", 1.0, 509.0, "murasame", "丛雨"),
        ]
        ranked = agg._rank_candidates(cands, SCOPE_CHARACTER)
        self.assertEqual(ranked[0].payload, "murasame")


class TestPluginCommands(unittest.IsolatedAsyncioTestCase):
    def _sample_work(self, english: bool = False) -> GalgameWork:
        return GalgameWork(
            title="千恋＊万花",
            original_title="Senren * Banka",
            developer="柚子社",
            developer_original="ゆずソフト",
            release_date="2016-07-29",
            rating=7.6,
            vote_count=5566,
            tags=("奇幻", "恋爱", "ADV"),
            summary=(
                "The village of Hoori lies deep in the mountains and is famous for Murasamemaru."
                if english
                else "穗织是一座群山环抱的温泉小镇，主角意外折断神刀丛雨丸的故事。"
            ),
            cover_url="https://example.com/cover.jpg",
            cover_is_nsfw=False,
            characters=(
                GalgameCharacter(
                    name="朝武芳乃",
                    original_name="朝武 芳乃",
                    role="主要角色",
                    cv="遥そら",
                    description=(
                        "The shrine princess of Hoori's Shrine who tries to act cool."
                        if english
                        else "穗织建实神社的巫女姬。"
                    ),
                    image_url="https://example.com/yoshino.jpg",
                    is_nsfw_image=False,
                ),
                GalgameCharacter(
                    name="常陆茉子",
                    original_name="常陸 茉子",
                    role="主要角色",
                    cv="小鸟居夕花",
                    description="侍奉芳乃的忍者少女。",
                    image_url="https://example.com/mako.jpg",
                    is_nsfw_image=True,
                ),
            ),
            sources=("VNDB",),
            source_urls=(("VNDB", "https://vndb.org/v19073"),),
        )

    async def test_gal_help_and_space_routing(self):
        plugin = JimiGalgamePlugin(Context(), {"source": {"enable_llm_translate": False}})

        # 1. /gal 无参数返回说明
        ev_help = AstrMessageEvent("/gal")
        res_help = [r async for r in plugin.gal_help(ev_help)]
        self.assertEqual(len(res_help), 1)
        self.assertIn("/gal作品", res_help[0][1])
        self.assertIn("/gal角色", res_help[0][1])
        self.assertIn("/gal会社", res_help[0][1])

        # 2. /gal 千恋万花（裸参数）提示改用 /gal作品 并附指令说明
        ev_bare = AstrMessageEvent("/gal 千恋万花")
        res_bare = [r async for r in plugin.gal_help(ev_bare)]
        self.assertEqual(len(res_bare), 1)
        self.assertIn("/gal作品 千恋万花", res_bare[0][1])

        # 3. /gal 作品 千恋万花（带空格子词）自动路由到作品查询
        fake_png = b"\x89PNG\r\n\x1a\n" + b"\x00" * 32
        plugin.aggregator.lookup = AsyncMock(
            return_value=LookupResult(
                match_type=MATCH_WORK,
                matched_label="千恋＊万花",
                work=self._sample_work(),
            )
        )
        plugin.aggregator.download_image = AsyncMock(return_value=fake_png)
        ev_space = AstrMessageEvent("/gal 作品 千恋万花", platform="aiocqhttp")
        res_space = [r async for r in plugin.gal_help(ev_space)]
        self.assertEqual(res_space, [])
        self.assertEqual(len(ev_space.sent_chains[0].chain[0].nodes), 4)

        await plugin.terminate()

    async def test_gal_work_forward_format_and_llm_translate_and_nsfw(self):
        llm_json = json.dumps(
            {
                "summary": "穗织是一座群山环绕的温泉乡，以神刀丛雨丸闻名。",
                "c0": "穗织神社的巫女姬，总是努力装作冷静沉稳。",
            },
            ensure_ascii=False,
        )
        ctx = Context(llm_reply=llm_json)
        plugin = JimiGalgamePlugin(ctx, {})
        plugin.aggregator.lookup = AsyncMock(
            return_value=LookupResult(
                match_type=MATCH_WORK,
                matched_label="千恋＊万花",
                work=self._sample_work(english=True),
            )
        )
        fake_png = b"\x89PNG\r\n\x1a\n" + b"\x00" * 32
        plugin.aggregator.download_image = AsyncMock(return_value=fake_png)

        event = AstrMessageEvent("/gal作品 千恋万花", platform="aiocqhttp", self_id="88888")
        replies = [item async for item in plugin.gal_work(event)]
        self.assertEqual(replies, [])
        self.assertEqual(ctx.llm_calls, 1)

        nodes = event.sent_chains[0].chain[0].nodes
        self.assertEqual(len(nodes), 4)
        self.assertIn("《千恋＊万花》", nodes[0].content[0].text)
        self.assertIn("穗织是一座群山环绕的温泉乡", nodes[0].content[0].text)
        self.assertIsInstance(nodes[1].content[1], Image)
        self.assertEqual(nodes[2].name, "朝武芳乃")
        self.assertIsInstance(nodes[2].content[1], Image)
        # 常陆茉子立绘被 NSFW 过滤但保留文字
        self.assertEqual(nodes[3].name, "常陆茉子")
        self.assertEqual(len(nodes[3].content), 1)
        self.assertIn("立绘已按安全设置过滤", nodes[3].content[0].text)

        # 合并转发失败时降级普通图文
        event_fb = AstrMessageEvent("/gal作品 千恋万花", platform="aiocqhttp")
        event_fb.fail_send = True
        replies_fb = [item async for item in plugin.gal_work(event_fb)]
        self.assertEqual(len(replies_fb), 1)
        self.assertEqual(replies_fb[0][0], "chain")
        self.assertIsInstance(replies_fb[0][1][0], Plain)

        await plugin.terminate()

    async def test_gal_character_single_message_format(self):
        llm_json = json.dumps(
            {"char_desc": "穗织神社的巫女姬，性格认真且偶有孩子气的一面。"},
            ensure_ascii=False,
        )
        ctx = Context(llm_reply=llm_json)
        plugin = JimiGalgamePlugin(ctx, {})
        profile = CharacterProfile(
            name="朝武芳乃",
            original_name="朝武 芳乃",
            cv="遥そら",
            gender="女",
            birthday="5月22日",
            height="155cm",
            description="The shrine princess of Hoori's Shrine who tries to act cool.",
            image_url="https://example.com/yoshino.jpg",
            is_nsfw_image=False,
            appearances=(
                CharacterAppearance(
                    title="千恋＊万花",
                    release_date="2016-07-29",
                    role="主要角色",
                ),
            ),
            sources=("Bangumi", "VNDB"),
            source_urls=(("VNDB", "https://vndb.org/c44768"),),
        )
        plugin.aggregator.lookup = AsyncMock(
            return_value=LookupResult(
                match_type=MATCH_CHARACTER_PROFILE,
                matched_label="朝武芳乃",
                character=profile,
            )
        )
        fake_png = b"\x89PNG\r\n\x1a\n" + b"\x00" * 32
        plugin.aggregator.download_image = AsyncMock(return_value=fake_png)

        event = AstrMessageEvent("/gal角色 朝武芳乃", platform="aiocqhttp")
        replies = [r async for r in plugin.gal_character(event)]
        # 必须直接以单条图文消息返回，不发送 QQ 合并转发聊天记录
        self.assertEqual(event.sent_chains, [])
        self.assertEqual(len(replies), 1)
        self.assertEqual(replies[0][0], "chain")
        chain = replies[0][1]
        self.assertEqual(len(chain), 2)
        self.assertIsInstance(chain[0], Plain)
        self.assertIsInstance(chain[1], Image)
        text = chain[0].text
        self.assertIn("【角色】朝武芳乃", text)
        self.assertIn("配音：遥そら", text)
        self.assertIn("基础属性：女 / 5月22日 / 155cm", text)
        self.assertIn("《千恋＊万花》（2016 · 主要角色）", text)
        self.assertIn("穗织神社的巫女姬", text)

        # 未关联 Galgame 的角色提示未找到
        plugin.aggregator.lookup = AsyncMock(return_value=None)
        ev_none = AstrMessageEvent("/gal角色 路飞", platform="aiocqhttp")
        res_none = [r async for r in plugin.gal_character(ev_none)]
        self.assertIn("未找到与「路飞」匹配的 Galgame 角色", res_none[0][1])

        await plugin.terminate()

    async def test_gal_studio_forward_chat_history_without_work_synopsis(self):
        plugin = JimiGalgamePlugin(Context(), {"source": {"enable_llm_translate": False}})
        studio = StudioInfo(
            name="柚子社",
            original_name="ゆずソフト",
            description="日本知名萌系 Galgame 制作会社，以精致画风和轻松纯爱剧情著称。",
            source_url="https://vndb.org/p98",
            source="VNDB",
            sources=("Bangumi", "VNDB"),
            source_urls=(
                ("Bangumi", "https://bgm.tv/person/7175"),
                ("VNDB", "https://vndb.org/p98"),
            ),
            works=(
                RelatedWork(
                    title="魔女的夜宴",
                    original_title="サノバウィッチ",
                    release_date="2015-02-27",
                    rating=7.8,
                    cover_url="https://example.com/sw.jpg",
                    source_url="https://vndb.org/v16044",
                ),
                RelatedWork(
                    title="千恋＊万花",
                    release_date="2016-07-29",
                    rating=7.6,
                    cover_url="https://example.com/sb.jpg",
                    source_url="https://vndb.org/v19073",
                ),
            ),
        )
        plugin.aggregator.lookup = AsyncMock(
            return_value=LookupResult(
                match_type=MATCH_STUDIO_LIST,
                matched_label="柚子社",
                studio=studio,
            )
        )
        fake_png = b"\x89PNG\r\n\x1a\n" + b"\x00" * 32
        plugin.aggregator.download_image = AsyncMock(return_value=fake_png)

        ev = AstrMessageEvent("/gal会社 柚子社", platform="aiocqhttp")
        replies = [r async for r in plugin.gal_studio(ev)]
        self.assertEqual(replies, [])
        self.assertEqual(len(ev.sent_chains), 1)
        nodes = ev.sent_chains[0].chain[0].nodes
        # 第 1 条会社介绍 + 后续每部作品 1 条消息（共 3 条）
        self.assertEqual(len(nodes), 3)
        self.assertIn("【制作会社】柚子社", nodes[0].content[0].text)
        self.assertIn("【会社介绍】", nodes[0].content[0].text)
        self.assertEqual(len(nodes[0].content), 1)
        self.assertIn("1. 《魔女的夜宴》", nodes[1].content[0].text)
        self.assertNotIn("【剧情简介】", nodes[1].content[0].text)
        self.assertIsInstance(nodes[1].content[1], Image)
        self.assertIn("2. 《千恋＊万花》", nodes[2].content[0].text)
        self.assertIsInstance(nodes[2].content[1], Image)

        # 上游失败提示
        plugin.aggregator.lookup = AsyncMock(side_effect=SourceError("timeout"))
        ev_err = AstrMessageEvent("/gal会社 柚子社", platform="aiocqhttp")
        res_err = [r async for r in plugin.gal_studio(ev_err)]
        self.assertIn("暂时无法连接", res_err[0][1])

        await plugin.terminate()

    async def test_ymgal_and_bangumi_single_protagonist_include_heroines(self):
        ym = YmgalClient(Settings())
        char_details = {
            101: {"name": "有地 将臣", "chineseName": "有地将臣", "introduction": "男主角。", "mainImg": "https://img/101.jpg"},
            102: {"name": "朝武 芳乃", "chineseName": "朝武芳乃", "introduction": "穗织神社巫女姬。", "mainImg": "https://img/102.jpg"},
            103: {"name": "常陸 茉子", "chineseName": "常陆茉子", "introduction": "侍奉芳乃的忍者。", "mainImg": "https://img/103.jpg"},
            104: {"name": "ムラサメ", "chineseName": "丛雨", "introduction": "神刀丛雨丸的管理者。", "mainImg": "https://img/104.jpg"},
        }

        async def _fake_ym_char(session, cid):
            return char_details.get(cid)

        ym.get_character_raw = _fake_ym_char
        ym_chars = await ym._build_characters(
            None,
            [
                {"cid": 101, "cvId": None, "characterPosition": 1},
                {"cid": 102, "cvId": 202, "characterPosition": 2},
                {"cid": 103, "cvId": 203, "characterPosition": 2},
                {"cid": 104, "cvId": 204, "characterPosition": 2},
            ],
            {},
            {"202": {"name": "遥そら"}, "203": {"name": "小鳥居夕花"}, "204": {"name": "佐藤みかん"}},
            main_only=True,
            max_characters=8,
        )
        self.assertEqual([c.name for c in ym_chars], ["有地将臣", "朝武芳乃", "常陆茉子", "丛雨"])
        self.assertEqual(ym_chars[0].role, "主角")
        self.assertEqual(ym_chars[1].role, "主要角色")

        bgm = BangumiClient(Settings())
        bgm.get_character_detail = AsyncMock(return_value=None)
        bgm_chars = await bgm._build_characters(
            None,
            [
                {"id": 1, "name": "有地将臣", "relation": "主角", "summary": "男主"},
                {"id": 2, "name": "朝武芳乃", "relation": "配角", "summary": "女主1"},
                {"id": 3, "name": "常陆茉子", "relation": "配角", "summary": "女主2"},
            ],
            main_only=True,
            max_characters=8,
            pinned_character_id=None,
        )
        self.assertEqual([c.name for c in bgm_chars], ["有地将臣", "朝武芳乃", "常陆茉子"])

    async def test_murasame_when_bangumi_blocked_uses_llm_alias_and_ymgal(self):
        # 复现国内服务器场景：Bangumi 超时，VNDB 仅凭「叢雨」返回冷门 3 票角色 c23603
        llm_replies = [
            json.dumps({"names": ["ムラサメ", "Murasame"], "works": ["千恋＊万花"]}, ensure_ascii=False),
        ]

        class _SeqContext(Context):
            async def get_current_chat_provider_id(self, umo=None):
                return "mock_provider"

            async def llm_generate(self, chat_provider_id: str, prompt: str, system_prompt: str = ""):
                self.llm_calls += 1
                reply = llm_replies.pop(0) if llm_replies else "{}"
                return types.SimpleNamespace(completion_text=reply)

        plugin = JimiGalgamePlugin(_SeqContext(), {})
        agg = plugin.aggregator
        agg._get_session = AsyncMock(return_value=object())

        # Bangumi 模拟国内超时
        agg.bangumi.search_characters = AsyncMock(side_effect=SourceError("Bangumi timeout"))

        obscure_hit = VndbCharacterHit(
            char_id="c23603",
            name="Murasame Ayu",
            original_name="叢雨 あゆ",
            aliases=(),
            description="",
            sex="女",
            birthday="",
            height="",
            image_url="",
            is_nsfw_image=False,
            vns=({"id": "v3202", "title": "Miko x Mono", "alttitle": "みこ×もの", "votecount": 3, "role": "primary", "spoiler": 0},),
        )
        real_hit = VndbCharacterHit(
            char_id="c44770",
            name="Murasame",
            original_name="ムラサメ",
            aliases=(),
            description="The caretaker of the divine blade Murasamemaru.",
            sex="女",
            birthday="",
            height="",
            image_url="https://t.vndb.org/ch/murasame.jpg",
            is_nsfw_image=False,
            vns=(
                {
                    "id": "v19073",
                    "title": "Senren * Banka",
                    "alttitle": "千恋＊万花",
                    "titles": [{"lang": "zh-Hans", "title": "千恋＊万花", "official": True, "main": False}],
                    "released": "2016-07-29",
                    "rating": 76.4,
                    "votecount": 5566,
                    "role": "primary",
                    "spoiler": 0,
                },
            ),
        )

        async def _fake_vndb_search(session, keyword, limit=8):
            if keyword in ("ムラサメ", "Murasame"):
                return [real_hit]
            return [obscure_hit]

        agg.vndb.search_characters = _fake_vndb_search
        agg.vndb.get_character_profile = AsyncMock(
            return_value=CharacterProfile(
                name="ムラサメ",
                original_name="Murasame",
                cv="佐藤 みかん",
                gender="女",
                description="The caretaker of the divine blade Murasamemaru.",
                image_url="https://t.vndb.org/ch/murasame.jpg",
                appearances=(
                    CharacterAppearance(
                        title="千恋＊万花",
                        original_title="千恋＊万花",
                        release_date="2016-07-29",
                        role="主要角色",
                    ),
                ),
                sources=("VNDB",),
                source_urls=(("VNDB", "https://vndb.org/c44770"),),
            )
        )
        # 月幕可用，补齐原生中文名与中文介绍
        agg.ymgal.search_games = AsyncMock(
            return_value=[
                YmgalSearchHit(
                    gid=22222,
                    name="千恋＊万花",
                    chinese_name="千恋万花",
                    org_id=10,
                    org_name="柚子社",
                    release_date="2016-07-29",
                    main_img="",
                    score="",
                )
            ]
        )
        agg.ymgal.get_game_raw = AsyncMock(
            return_value={
                "game": {"gid": 22222, "name": "千恋＊万花", "chineseName": "千恋万花"},
                "cidMapping": {"9001": {"cid": 9001, "name": "ムラサメ", "mainImg": "https://store.ymgal.games/m.jpg"}},
            }
        )
        agg.ymgal.get_character_raw = AsyncMock(
            return_value={
                "cid": 9001,
                "name": "ムラサメ",
                "chineseName": "丛雨",
                "introduction": "栖身在神刀丛雨丸中的幼刀少女。",
                "mainImg": "https://store.ymgal.games/m.jpg",
                "gender": 2,
            }
        )
        agg.download_image = AsyncMock(return_value=b"\x89PNG\r\n\x1a\n" + b"\x00" * 32)

        ev = AstrMessageEvent("/gal角色 丛雨", platform="aiocqhttp")
        replies = [r async for r in plugin.gal_character(ev)]
        self.assertEqual(len(replies), 1)
        text = replies[0][1][0].text
        self.assertIn("【角色】丛雨", text)
        self.assertIn("《千恋＊万花》", text)
        self.assertIn("栖身在神刀丛雨丸中的幼刀少女", text)
        self.assertNotIn("叢雨 あゆ", text)

        await plugin.terminate()

    async def test_murasame_without_llm_falls_back_to_ymgal_character_search(self):
        # 复现无大模型 + Bangumi 超时场景：自动通过月幕倒排检索找到千恋万花的丛雨
        plugin = JimiGalgamePlugin(Context(), {"source": {"enable_llm_translate": False}})
        agg = plugin.aggregator
        agg._get_session = AsyncMock(return_value=object())
        agg.bangumi.search_characters = AsyncMock(side_effect=SourceError("Bangumi timeout"))
        agg.vndb.search_characters = AsyncMock(
            return_value=[
                VndbCharacterHit(
                    char_id="c23603",
                    name="Murasame Ayu",
                    original_name="叢雨 あゆ",
                    aliases=(),
                    description="",
                    sex="女",
                    birthday="",
                    height="",
                    image_url="",
                    is_nsfw_image=False,
                    vns=({"id": "v3202", "title": "Miko x Mono", "votecount": 3, "role": "primary", "spoiler": 0},),
                )
            ]
        )
        agg.ymgal.search_games = AsyncMock(
            return_value=[
                YmgalSearchHit(
                    gid=22222,
                    name="千恋＊万花",
                    chinese_name="千恋万花",
                    org_id=10,
                    org_name="柚子社",
                    release_date="2016-07-29",
                    main_img="",
                    score="",
                )
            ]
        )
        agg.ymgal.get_game_raw = AsyncMock(
            return_value={
                "game": {
                    "gid": 22222,
                    "name": "千恋＊万花",
                    "chineseName": "千恋万花",
                    "releaseDate": "2016-07-29",
                    "characters": [{"cid": 9001, "cvId": 8001, "characterPosition": 2}],
                },
                "cidMapping": {"9001": {"cid": 9001, "name": "ムラサメ", "mainImg": "https://store.ymgal.games/m.jpg"}},
                "pidMapping": {"8001": {"pid": 8001, "name": "佐藤みかん"}},
            }
        )
        agg.ymgal.get_character_raw = AsyncMock(
            return_value={
                "cid": 9001,
                "name": "ムラサメ",
                "chineseName": "丛雨",
                "introduction": "神刀丛雨丸的管理者。",
                "mainImg": "https://store.ymgal.games/m.jpg",
                "gender": 2,
            }
        )
        agg.download_image = AsyncMock(return_value=b"\x89PNG\r\n\x1a\n" + b"\x00" * 32)

        ev = AstrMessageEvent("/gal角色 丛雨", platform="aiocqhttp")
        replies = [r async for r in plugin.gal_character(ev)]
        self.assertEqual(len(replies), 1)
        text = replies[0][1][0].text
        self.assertIn("【角色】丛雨", text)
        self.assertIn("《千恋万花》", text)
        self.assertIn("配音：佐藤みかん", text)
        self.assertNotIn("叢雨 あゆ", text)

        await plugin.terminate()


if __name__ == "__main__":
    unittest.main()
