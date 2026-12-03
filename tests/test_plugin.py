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
from astrbot_plugin_galgame.baike_client import BaikeHint, BaikeHintClient, parse_baike_payload  # noqa: E402
from astrbot_plugin_galgame.bangumi_client import BangumiClient  # noqa: E402
from astrbot_plugin_galgame.cache import ImageCache, TTLCache  # noqa: E402
from astrbot_plugin_galgame.main import (  # noqa: E402
    JimiGalgamePlugin,
    _extract_llm_text,
    _parse_json_object,
)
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
        self.assertIn("character_max_results", schema["search"]["items"])
        self.assertIn("character_max_works", schema["search"]["items"])

        defaults = Settings.from_config({})
        self.assertEqual(defaults.source_strategy, "auto")
        self.assertEqual(defaults.studio_work_sort, "top_rated")
        self.assertEqual(defaults.studio_max_works, 10)
        self.assertEqual(defaults.character_max_results, 5)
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
                "character_max_results": 99,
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
        self.assertEqual(s.character_max_results, 10)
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

        # Bangumi 模拟国内超时、百科返回空，验证 LLM 别名回退链路
        agg.bangumi.search_characters = AsyncMock(side_effect=SourceError("Bangumi timeout"))
        agg.baike.resolve = AsyncMock(return_value=None)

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
        agg.baike.resolve = AsyncMock(return_value=None)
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

    def test_baike_payload_parsing_and_domain_filtering(self):
        # 1. 千恋*万花 丛雨（含 sup 脚注）
        murasame = parse_baike_payload(
            {
                "title": "丛雨",
                "desc": "《千恋*万花》中的角色",
                "abstract": "丛雨，恋爱冒险游戏《千恋*万花》及其衍生作品中的角色。",
                "card": [
                    {"name": "中文名", "value": ["丛雨"]},
                    {"name": "外文名", "value": ["ムラサメ"]},
                    {"name": "别名", "value": ['幼刀<sup>2</sup><a name="ref_2"></a>、朝武丛雨']},
                    {"name": "登场作品", "value": ["游戏《千恋*万花》及其衍生作品"]},
                ],
            },
            SCOPE_CHARACTER,
            "丛雨",
        )
        self.assertIsNotNone(murasame)
        assert murasame is not None
        self.assertIn("ムラサメ", murasame.alias_names)
        self.assertIn("千恋*万花", murasame.work_hints)

        # 2. 樱小路露娜（外文名含括号假名）与绫地宁宁（外文名含日文汉字与 sup）
        luna = parse_baike_payload(
            {
                "title": "樱小路露娜",
                "desc": "游戏《近月少女的礼仪》及其衍生作品的女主角",
                "abstract": "恋爱冒险游戏《近月少女的礼仪》女主角之一。",
                "card": [
                    {"name": "中文名", "value": ["樱小路露娜"]},
                    {"name": "外文名", "value": ["桜小路ルナ（さくらこうじるな）"]},
                    {"name": "登场作品", "value": ["月に寄りそう乙女の作法（近月少女的礼仪）"]},
                ],
            },
            SCOPE_CHARACTER,
            "樱小路露娜",
        )
        self.assertIsNotNone(luna)
        assert luna is not None
        self.assertEqual(luna.alias_names[0], "桜小路ルナ")
        self.assertIn("近月少女的礼仪", luna.work_hints)

        nene = parse_baike_payload(
            {
                "title": "绫地宁宁",
                "desc": "游戏《魔女的夜宴》中的女主角",
                "abstract": "美少女游戏品牌Yuzu-Soft制作的《魔女的夜宴》中的女主角。",
                "card": [
                    {"name": "中文名", "value": ["绫地宁宁"]},
                    {"name": "外文名", "value": ["日：綾地 寧々（あやち ねね）<sup>5</sup>", "罗马音：ayachi nene"]},
                    {"name": "登场作品", "value": ["魔女的夜宴"]},
                ],
            },
            SCOPE_CHARACTER,
            "绫地宁宁",
        )
        self.assertIsNotNone(nene)
        assert nene is not None
        self.assertIn("綾地 寧々", nene.alias_names)
        self.assertIn("ayachi nene", nene.alias_names)

        # 3. 柚子社（社团模式）
        yuzu = parse_baike_payload(
            {
                "title": "柚子社",
                "desc": "日本游戏制作公司",
                "abstract": "柚子社是日本一家美少女游戏制作公司。",
                "card": [{"name": "外文名", "value": ["ゆずソフト", "Yuzu-Soft"]}],
            },
            SCOPE_STUDIO,
            "柚子社",
        )
        self.assertIsNotNone(yuzu)
        assert yuzu is not None
        self.assertEqual(yuzu.alias_names[0], "ゆずソフト")

        # 4. 严格过滤非 Galgame 条目（漫画、手游 MOBA、历史人物）
        for bad_kw, bad_payload in (
            (
                "路飞",
                {
                    "title": "蒙奇·D·路飞",
                    "desc": "日本漫画《航海王》及其衍生作品中的男主角",
                    "abstract": "漫画《航海王》主角。",
                    "card": [{"name": "外文名", "value": ["モンキー・D・ルフィ"]}],
                },
            ),
            (
                "露娜",
                {
                    "title": "露娜",
                    "desc": "手游《王者荣耀》中的角色",
                    "abstract": "王者荣耀中的战士法师英雄。",
                    "card": [{"name": "登场作品", "value": ["王者荣耀"]}],
                },
            ),
            (
                "芳乃",
                {
                    "title": "芳乃",
                    "desc": "漫画《猫神八百万》及其衍生作品中的角色",
                    "abstract": "漫画角色。",
                    "card": [{"name": "外文名", "value": ["よしの"]}],
                },
            ),
            (
                "宁宁",
                {
                    "title": "宁宁",
                    "desc": "日本战国时代大名丰臣秀吉之妻",
                    "abstract": "历史人物。",
                    "card": [{"name": "别名", "value": ["北政所"]}],
                },
            ),
        ):
            self.assertIsNone(
                parse_baike_payload(bad_payload, SCOPE_CHARACTER, bad_kw),
                f"应过滤非 Galgame 词条：{bad_kw}",
            )

    async def test_murasame_when_bangumi_blocked_and_llm_429_uses_baike_bridge(self):
        # 复现国内服务器：Bangumi 超时 + 免费模型 429 限流 -> 百科确定性桥接直出《千恋＊万花》丛雨且不触发 LLM
        class _Fail429Context(Context):
            async def get_current_chat_provider_id(self, umo=None):
                return "free_provider"

            async def llm_generate(self, chat_provider_id: str, prompt: str, system_prompt: str = ""):
                self.llm_calls += 1
                raise RuntimeError("Error code: 429 - Too many requests for this free model")

        ctx = _Fail429Context()
        plugin = JimiGalgamePlugin(ctx, {})
        agg = plugin.aggregator
        agg._get_session = AsyncMock(return_value=object())
        agg.bangumi.search_characters = AsyncMock(side_effect=SourceError("Bangumi timeout"))
        agg.baike.resolve = AsyncMock(
            return_value=BaikeHint(
                cn_name="丛雨",
                alias_names=("ムラサメ",),
                work_hints=("千恋*万花",),
                description="丛雨，恋爱冒险游戏《千恋*万花》中的角色。",
            )
        )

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
            vns=({"id": "v3202", "title": "Miko x Mono", "votecount": 3, "role": "primary", "spoiler": 0},),
        )
        real_hit = VndbCharacterHit(
            char_id="c44770",
            name="Murasame",
            original_name="ムラサメ",
            aliases=(),
            description="The caretaker of Murasamemaru.",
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
                    "titles": [{"lang": "zh-Hans", "title": "千恋＊万花", "official": True}],
                    "released": "2016-07-29",
                    "votecount": 5566,
                    "role": "primary",
                    "spoiler": 0,
                },
            ),
        )

        async def _fake_vndb(session, keyword, limit=8):
            return [real_hit] if keyword == "ムラサメ" else [obscure_hit]

        agg.vndb.search_characters = _fake_vndb
        agg.vndb.get_character_profile = AsyncMock(
            return_value=CharacterProfile(
                name="ムラサメ",
                original_name="Murasame",
                cv="佐藤 みかん",
                gender="女",
                description="The caretaker of Murasamemaru.",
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
                "introduction": "寄宿于神刀丛雨丸中的少女。",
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
        self.assertIn("寄宿于神刀丛雨丸中的少女", text)
        # 百科已确定性命中且月幕已补齐中文简介，完全不消耗 LLM 额度
        self.assertEqual(ctx.llm_calls, 0)

        await plugin.terminate()

    async def test_llm_hallucination_murasaki_rejected_and_falls_back_to_ymgal_murasame(self):
        # 精确复现诊断日志 12:58:07 故障：小模型把「丛雨」幻觉成「ムラサキ」（多娜多娜·村崎）
        class _HallucinatingContext(Context):
            async def get_current_chat_provider_id(self, umo=None):
                return "weak_free_model"

            async def llm_generate(self, chat_provider_id: str, prompt: str, system_prompt: str = ""):
                self.llm_calls += 1
                return types.SimpleNamespace(
                    completion_text=json.dumps(
                        {"works": ["千恋＊万花"], "names": ["ムラサキ", "Murasaki"]},
                        ensure_ascii=False,
                    )
                )

        plugin = JimiGalgamePlugin(_HallucinatingContext(), {})
        agg = plugin.aggregator
        agg._get_session = AsyncMock(return_value=object())
        agg.bangumi.search_characters = AsyncMock(side_effect=SourceError("Bangumi timeout"))
        agg.baike.resolve = AsyncMock(return_value=None)

        murasaki_hit = VndbCharacterHit(
            char_id="c92320",
            name="Murasaki",
            original_name="ムラサキ",
            aliases=("村崎",),
            description="A scheming member of Halftone.",
            sex="男",
            birthday="",
            height="",
            image_url="",
            is_nsfw_image=False,
            vns=(
                {
                    "id": "v27519",
                    "title": "doHna:doHna -Issho ni Warui Koto o Shiyou-",
                    "alttitle": "ドーナドーナ いっしょにわるいことをしよう",
                    "votecount": 2792,
                    "role": "primary",
                    "spoiler": 0,
                },
            ),
        )

        async def _fake_vndb(session, keyword, limit=8):
            if keyword in ("ムラサキ", "Murasaki"):
                return [murasaki_hit]
            return []

        agg.vndb.search_characters = _fake_vndb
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
                "introduction": "寄宿在丛雨丸中的少女。",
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
        self.assertNotIn("村崎", text)
        self.assertNotIn("多娜多娜", text)

        await plugin.terminate()

    async def test_llm_hallucination_without_works_rejected_by_ymgal_cn_crosscheck(self):
        # 即使 LLM 未给作品线索且幻觉出「ムラサキ」，月幕回填中文名「村崎」与查询「丛雨」不符也必须拒绝
        class _BadLlmContext(Context):
            async def get_current_chat_provider_id(self, umo=None):
                return "weak_free_model"

            async def llm_generate(self, chat_provider_id: str, prompt: str, system_prompt: str = ""):
                return types.SimpleNamespace(
                    completion_text=json.dumps({"works": [], "names": ["ムラサキ"]}, ensure_ascii=False)
                )

        plugin = JimiGalgamePlugin(_BadLlmContext(), {})
        agg = plugin.aggregator
        agg._get_session = AsyncMock(return_value=object())
        agg.bangumi.search_characters = AsyncMock(side_effect=SourceError("Bangumi timeout"))
        agg.baike.resolve = AsyncMock(return_value=None)

        murasaki_hit = VndbCharacterHit(
            char_id="c92320",
            name="Murasaki",
            original_name="ムラサキ",
            aliases=("村崎",),
            description="",
            sex="男",
            birthday="",
            height="",
            image_url="",
            is_nsfw_image=False,
            vns=(
                {
                    "id": "v27519",
                    "title": "doHna:doHna",
                    "alttitle": "ドーナドーナ",
                    "votecount": 2792,
                    "role": "primary",
                    "spoiler": 0,
                },
            ),
        )

        async def _fake_vndb(session, keyword, limit=8):
            return [murasaki_hit] if keyword == "ムラサキ" else []

        agg.vndb.search_characters = _fake_vndb
        agg.vndb.get_character_profile = AsyncMock(
            return_value=CharacterProfile(
                name="ムラサキ",
                original_name="Murasaki",
                appearances=(
                    CharacterAppearance(
                        title="多娜多娜 一起干坏事吧",
                        original_title="ドーナドーナ",
                        role="主要角色",
                    ),
                ),
                sources=("VNDB",),
                source_urls=(("VNDB", "https://vndb.org/c92320"),),
            )
        )

        async def _fake_ym_games(session, keyword, limit=5):
            if "ドーナ" in keyword or "多娜" in keyword:
                return [
                    YmgalSearchHit(
                        gid=62661,
                        name="ドーナドーナ",
                        chinese_name="多娜多娜 一起干坏事吧",
                        org_id=1,
                        org_name="AliceSoft",
                        release_date="2020-11-27",
                        main_img="",
                        score="",
                    )
                ]
            return []

        agg.ymgal.search_games = _fake_ym_games
        agg.ymgal.get_game_raw = AsyncMock(
            return_value={
                "game": {"gid": 62661, "name": "ドーナドーナ", "chineseName": "多娜多娜 一起干坏事吧"},
                "cidMapping": {"62661": {"cid": 62661, "name": "ムラサキ"}},
            }
        )
        agg.ymgal.get_character_raw = AsyncMock(
            return_value={"cid": 62661, "name": "ムラサキ", "chineseName": "村崎", "introduction": "擅长陷害别人。"}
        )

        ev = AstrMessageEvent("/gal角色 丛雨", platform="aiocqhttp")
        replies = [r async for r in plugin.gal_character(ev)]
        self.assertEqual(len(replies), 1)
        # 幻觉候选「村崎」被交叉校验拒绝，绝不返回错误角色
        self.assertIn("未找到与「丛雨」匹配的 Galgame 角色", replies[0][1])

        await plugin.terminate()

    async def test_llm_429_does_not_double_call_legacy_text_chat(self):
        legacy_calls = 0

        class _LegacyProv:
            async def text_chat(self, prompt: str, system_prompt: str = ""):
                nonlocal legacy_calls
                legacy_calls += 1
                return types.SimpleNamespace(completion_text="{}")

        class _V4RateLimitContext(Context):
            async def get_current_chat_provider_id(self, umo=None):
                return "free_provider"

            async def llm_generate(self, chat_provider_id: str, prompt: str, system_prompt: str = ""):
                self.llm_calls += 1
                raise RuntimeError("Error code: 429 - Too many requests for this free model")

            async def get_using_provider_async(self, umo=None):
                return _LegacyProv()

        ctx = _V4RateLimitContext()
        plugin = JimiGalgamePlugin(ctx, {})
        ev = AstrMessageEvent("/gal角色 丛雨", platform="aiocqhttp")
        out = await plugin._call_astrbot_llm(ev, "sys", "usr", purpose="别名解析")
        self.assertEqual(out, "")
        self.assertEqual(ctx.llm_calls, 1)
        self.assertEqual(legacy_calls, 0)
        await plugin.terminate()

    def test_parse_json_and_extract_text_edge_cases(self):
        raw = '<think>尝试推断 {bad json} 看看</think>\n结果如下：{"works": ["千恋＊万花"], "names": ["ムラサメ"]}'
        self.assertEqual(
            _parse_json_object(raw),
            {"works": ["千恋＊万花"], "names": ["ムラサメ"]},
        )

        class _ChainResp:
            completion_text = ""

            class _Chain:
                def get_plain_text(self):
                    return '{"names": ["アトリ"]}'

            result_chain = _Chain()

        self.assertEqual(_extract_llm_text(_ChainResp()), '{"names": ["アトリ"]}')

    async def test_vndb_search_characters_kanji_kana_boundary_split(self):
        client = VndbClient(Settings())
        queried: list[str] = []

        async def _fake_post(session, endpoint, body):
            kw = body["filters"][2]
            queried.append(kw)
            if kw == "桜小路 ルナ":
                return [
                    {
                        "id": "c16244",
                        "name": "Sakurakouji Luna",
                        "original": "桜小路 ルナ",
                        "aliases": [],
                        "description": "",
                        "sex": ["f"],
                        "vns": [{"id": "v10680", "title": "Tsuki ni Yorisou Otome no Sahou", "votecount": 2000}],
                    }
                ]
            return []

        client._post = _fake_post
        hits = await client.search_characters(object(), "桜小路ルナ", limit=5)
        self.assertIn("桜小路 ルナ", queried)
        self.assertEqual(len(hits), 1)
        self.assertEqual(hits[0].char_id, "c16244")

    async def test_degraded_fallback_not_cached_when_primary_source_failed(self):
        agg = GalgameAggregator(Settings())
        agg._get_session = AsyncMock(return_value=object())
        agg.bangumi.search_characters = AsyncMock(side_effect=SourceError("Bangumi timeout"))
        agg.baike.resolve = AsyncMock(return_value=None)
        agg.ymgal.search_games = AsyncMock(return_value=[])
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
        agg.vndb.get_character_profile = AsyncMock(
            return_value=CharacterProfile(
                name="叢雨 あゆ",
                appearances=(CharacterAppearance(title="Miko x Mono", role="主要角色"),),
                sources=("VNDB",),
            )
        )
        res = await agg.lookup(parse_gal_command("角色 丛雨"))
        self.assertIsNotNone(res)
        # 上游 Bangumi 失败且仅命中 3 票前缀弱匹配，不能污染长缓存
        self.assertIsNone(agg._query_cache.get(agg._cache_key(parse_gal_command("角色 丛雨"))))
        await agg.close()

    async def test_baike_client_retries_on_transient_errno(self):
        responses = [
            {"errno": 2},
            {
                "title": "丛雨",
                "desc": "《千恋*万花》中的角色",
                "abstract": "丛雨，恋爱冒险游戏《千恋*万花》中的角色。",
                "card": [
                    {"name": "中文名", "value": ["丛雨"]},
                    {"name": "外文名", "value": ["ムラサメ"]},
                    {"name": "登场作品", "value": ["游戏《千恋*万花》及其衍生作品"]},
                ],
            },
        ]
        calls = 0

        class _FakeResp:
            status = 200

            def __init__(self, payload):
                self._payload = payload

            async def json(self, content_type=None):
                return self._payload

            async def __aenter__(self):
                return self

            async def __aexit__(self, exc_type, exc, tb):
                return False

        class _FakeSession:
            def get(self, *args, **kwargs):
                nonlocal calls
                calls += 1
                return _FakeResp(responses.pop(0))

        client = BaikeHintClient(Settings())
        hint = await client.resolve(_FakeSession(), SCOPE_CHARACTER, "丛雨")
        self.assertEqual(calls, 2)
        self.assertIsNotNone(hint)
        assert hint is not None
        self.assertEqual(hint.alias_names, ("ムラサメ",))
        self.assertEqual(hint.work_hints, ("千恋*万花",))

    async def test_gal_character_multiple_matches_sent_as_forward_chat_history_with_batched_translate(self):
        # 命中多位高相关 Galgame 角色时，合并为一条 QQ 聊天记录（头节点 + 一位角色一节点），英文简介合并单次 LLM 翻译
        llm_reply = json.dumps(
            {
                "p0": "在原七海是主角的妹妹，性格贴心但其实很会照顾人。",
                "p1": "七海千秋是超高校级的游戏玩家。",
            },
            ensure_ascii=False,
        )
        ctx = Context(llm_reply=llm_reply)
        plugin = JimiGalgamePlugin(ctx, {})
        agg = plugin.aggregator

        p1 = CharacterProfile(
            name="在原七海",
            original_name="Arihara Nanami",
            cv="くすはら ゆい",
            gender="女",
            description="The protagonist's younger sister who is always caring and reliable.",
            image_url="https://example.com/nanami1.png",
            appearances=(
                CharacterAppearance(
                    title="RIDDLE JOKER",
                    original_title="RIDDLE JOKER",
                    release_date="2018-03-30",
                    role="主要角色",
                ),
            ),
            sources=("VNDB",),
            source_urls=(("VNDB", "https://vndb.org/c64676"),),
        )
        p2 = CharacterProfile(
            name="七海千秋",
            original_name="Nanami Chiaki",
            cv="花澤 香菜",
            gender="女",
            description="The Ultimate Gamer who loves playing every genre of video games.",
            image_url="https://example.com/nanami2.png",
            appearances=(
                CharacterAppearance(
                    title="超级弹丸论破2 再见绝望学园",
                    original_title="スーパーダンガンロンパ2",
                    release_date="2012-07-26",
                    role="主要角色",
                ),
            ),
            sources=("VNDB",),
            source_urls=(("VNDB", "https://vndb.org/c10435"),),
        )
        agg.lookup = AsyncMock(
            return_value=LookupResult(
                match_type=MATCH_CHARACTER_PROFILE,
                matched_label=p1.name,
                character=p1,
                characters=(p1, p2),
            )
        )
        agg.download_image = AsyncMock(return_value=b"\x89PNG\r\n\x1a\n" + b"\x00" * 32)

        ev = AstrMessageEvent("/gal角色 七海", platform="aiocqhttp")
        replies = [r async for r in plugin.gal_character(ev)]
        # QQ 合并转发通过 event.send 发送，不再额外 yield 普通回复
        self.assertEqual(replies, [])
        self.assertEqual(len(ev.sent_chains), 1)
        nodes_comp = ev.sent_chains[0].chain[0]
        self.assertIsInstance(nodes_comp, Nodes)
        # 节点 1 为汇总头 + 后面 2 个角色节点 = 共 3 个节点
        self.assertEqual(len(nodes_comp.nodes), 3)
        header_text = nodes_comp.nodes[0].content[0].text
        self.assertIn("共匹配到 2 位", header_text)
        self.assertIn("在原七海", header_text)
        self.assertIn("七海千秋", header_text)
        # 每个角色节点的发送者名称为角色名，正文已翻译为中文且附带立绘
        self.assertEqual(nodes_comp.nodes[1].name, "在原七海")
        self.assertIn("在原七海是主角的妹妹", nodes_comp.nodes[1].content[0].text)
        self.assertIsInstance(nodes_comp.nodes[1].content[1], Image)
        self.assertEqual(nodes_comp.nodes[2].name, "七海千秋")
        self.assertIn("超高校级的游戏玩家", nodes_comp.nodes[2].content[0].text)
        self.assertIsInstance(nodes_comp.nodes[2].content[1], Image)
        # 两位角色的英文介绍合并在单次 LLM 调用内完成
        self.assertEqual(ctx.llm_calls, 1)

        await plugin.terminate()

    async def test_gal_character_multi_fallback_when_forward_disabled_or_failed(self):
        plugin = JimiGalgamePlugin(
            Context(),
            {"source": {"enable_llm_translate": False}, "display": {"qq_forward": True}},
        )
        agg = plugin.aggregator
        p1 = CharacterProfile(
            name="小木曾雪菜",
            original_name="小木曽 雪菜",
            description="峰城大附属学园的学园偶像。",
            image_url="https://example.com/setsuna.png",
            appearances=(CharacterAppearance(title="白色相簿2", role="主要角色"),),
            sources=("VNDB",),
        )
        p2 = CharacterProfile(
            name="天羽雪菜",
            description="另一位同名角色。",
            appearances=(CharacterAppearance(title="测试作品", role="主要角色"),),
            sources=("VNDB",),
        )
        agg.lookup = AsyncMock(
            return_value=LookupResult(
                match_type=MATCH_CHARACTER_PROFILE,
                matched_label=p1.name,
                character=p1,
                characters=(p1, p2),
            )
        )
        agg.download_image = AsyncMock(return_value=b"\x89PNG\r\n\x1a\n" + b"\x00" * 32)

        ev = AstrMessageEvent("/gal角色 雪菜", platform="aiocqhttp")
        ev.fail_send = True
        replies = [r async for r in plugin.gal_character(ev)]
        self.assertEqual(len(replies), 1)
        kind, chain = replies[0]
        self.assertEqual(kind, "chain")
        self.assertIn("【角色】小木曾雪菜", chain[0].text)
        self.assertIn("【其他匹配角色】", chain[0].text)
        self.assertIn("天羽雪菜（《测试作品》）", chain[0].text)
        self.assertIsInstance(chain[1], Image)

        await plugin.terminate()

    async def test_aggregator_multi_character_smart_filter_dedup_and_max_results(self):
        # 场景1：跨源去重 + 保留高相关多角色 + 过滤冷门杂项
        agg = GalgameAggregator(Settings.from_config({"search": {"character_max_results": 5}}))
        agg._get_session = AsyncMock(return_value=object())
        agg.baike.resolve = AsyncMock(return_value=None)
        agg.ymgal.search_games = AsyncMock(return_value=[])

        from astrbot_plugin_galgame.bangumi_client import BgmCharacterHit

        agg.bangumi.search_characters = AsyncMock(
            return_value=[
                BgmCharacterHit(
                    character_id=1001,
                    name="小木曽雪菜",
                    aliases=("小木曾雪菜",),
                    summary="白学女主。",
                    image_url="",
                    nsfw=False,
                    collects=800,
                ),
                BgmCharacterHit(
                    character_id=1002,
                    name="天羽雪菜",
                    aliases=("天羽雪菜",),
                    summary="另一部作品女主。",
                    image_url="",
                    nsfw=False,
                    collects=90,
                ),
                BgmCharacterHit(
                    character_id=1003,
                    name="冷门雪菜路人",
                    aliases=(),
                    summary="",
                    image_url="",
                    nsfw=False,
                    collects=2,
                ),
            ]
        )
        agg.vndb.search_characters = AsyncMock(
            return_value=[
                # 与 Bangumi 1001 为同一角色，应跨源去重
                VndbCharacterHit(
                    char_id="c111",
                    name="Ogiso Setsuna",
                    original_name="小木曽 雪菜",
                    aliases=(),
                    description="",
                    sex="女",
                    birthday="",
                    height="",
                    image_url="",
                    is_nsfw_image=False,
                    vns=({"id": "v2920", "title": "WHITE ALBUM 2", "votecount": 5000, "role": "primary", "spoiler": 0},),
                ),
                # 冷门 3 票杂项，应被智能过滤
                VndbCharacterHit(
                    char_id="c999",
                    name="Obscure Yukina",
                    original_name="雪菜 路人",
                    aliases=(),
                    description="",
                    sex="女",
                    birthday="",
                    height="",
                    image_url="",
                    is_nsfw_image=False,
                    vns=({"id": "v9999", "title": "Obscure VN", "votecount": 3, "role": "primary", "spoiler": 0},),
                ),
            ]
        )

        async def _fake_bgm_profile(session, cid, max_works=5):
            if cid == 1001:
                return CharacterProfile(
                    name="小木曾雪菜",
                    original_name="小木曽雪菜",
                    appearances=(CharacterAppearance(title="WHITE ALBUM 2", original_title="WHITE ALBUM 2", role="主角"),),
                    sources=("Bangumi",),
                    source_urls=(("Bangumi", "https://bgm.tv/character/1001"),),
                )
            if cid == 1002:
                return CharacterProfile(
                    name="天羽雪菜",
                    original_name="天羽雪菜",
                    appearances=(CharacterAppearance(title="另一部作品", role="主角"),),
                    sources=("Bangumi",),
                    source_urls=(("Bangumi", "https://bgm.tv/character/1002"),),
                )
            return None

        agg.bangumi.get_character_profile = _fake_bgm_profile
        agg.bangumi.get_character_detail = AsyncMock(return_value=None)
        agg.vndb.get_character_profile = AsyncMock(
            return_value=CharacterProfile(
                name="小木曽 雪菜",
                original_name="Ogiso Setsuna",
                appearances=(CharacterAppearance(title="WHITE ALBUM 2", original_title="WHITE ALBUM 2", role="主角"),),
                sources=("VNDB",),
                source_urls=(("VNDB", "https://vndb.org/c111"),),
            )
        )

        res = await agg.lookup(parse_gal_command("角色 雪菜"))
        self.assertIsNotNone(res)
        assert res is not None
        # 去重掉重复的 VNDB 小木曽雪菜、过滤掉冷门 2 收藏/3 票路人，恰好保留 2 位高相关角色
        self.assertEqual([c.name for c in res.characters], ["小木曾雪菜", "天羽雪菜"])
        await agg.close()

        # 场景2：character_max_results=1 时只返回 1 位角色
        agg_one = GalgameAggregator(Settings.from_config({"search": {"character_max_results": 1}}))
        agg_one._get_session = AsyncMock(return_value=object())
        agg_one.baike.resolve = AsyncMock(return_value=None)
        agg_one.ymgal.search_games = AsyncMock(return_value=[])
        agg_one.bangumi.search_characters = agg.bangumi.search_characters
        agg_one.vndb.search_characters = AsyncMock(return_value=[])
        agg_one.bangumi.get_character_profile = _fake_bgm_profile

        res_one = await agg_one.lookup(parse_gal_command("角色 雪菜"))
        self.assertIsNotNone(res_one)
        assert res_one is not None
        self.assertEqual([c.name for c in res_one.characters], ["小木曾雪菜"])
        await agg_one.close()


if __name__ == "__main__":
    unittest.main()
