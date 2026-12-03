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

        async def llm_generate(self, chat_provider_id: str, prompt: str, system_prompt: str = ""):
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
    MATCH_CHARACTER,
    MATCH_STUDIO,
    MATCH_STUDIO_LIST,
    SCOPE_AUTO,
    SCOPE_CHARACTER,
    SCOPE_STUDIO,
    SCOPE_WORK,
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
from astrbot_plugin_galgame.vndb_client import VndbClient  # noqa: E402
from astrbot_plugin_galgame.ymgal_client import YmgalClient  # noqa: E402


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

        p_studio = parse_gal_command("社团：柚子社")
        self.assertEqual(p_studio.scope, SCOPE_STUDIO)
        self.assertEqual(p_studio.keyword, "柚子社")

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

        defaults = Settings.from_config({})
        self.assertEqual(defaults.source_strategy, "auto")
        self.assertEqual(defaults.studio_query_mode, "top_rated")
        self.assertEqual(defaults.max_characters, 8)
        self.assertTrue(defaults.qq_forward)
        self.assertTrue(defaults.filter_nsfw_images)
        self.assertTrue(defaults.enable_llm_translate)

    def test_settings_clamping(self):
        cfg = {
            "source": {"strategy": "invalid", "request_timeout": 999},
            "search": {"max_characters": 99, "max_summary_length": 10},
            "display": {"qq_forward": False, "filter_nsfw_images": False},
            "cache": {"concurrency": 50, "image_max_mib": -5},
        }
        s = Settings.from_config(cfg)
        self.assertEqual(s.source_strategy, "auto")
        self.assertEqual(s.request_timeout, 60)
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
        # 保留 VNDB 的 NSFW 风险标记
        self.assertTrue(merged.characters[0].is_nsfw_image)

    def test_dimension_arbitration_prefers_studio_for_studio_query(self):
        agg = GalgameAggregator(Settings())
        cands = [
            _Candidate(SCOPE_WORK, "bangumi", 0.55, 100.0, None, "柚子时钟"),
            _Candidate(SCOPE_STUDIO, "vndb", 1.0, 200.0, None, "柚子社"),
        ]
        best = agg._pick_best_candidate(cands, SCOPE_AUTO)
        self.assertIsNotNone(best)
        self.assertEqual(best.dimension, SCOPE_STUDIO)

        # 精确命中知名社团（如 Key）时，优于冷门同名角色
        tie_cands = [
            _Candidate(SCOPE_CHARACTER, "vndb", 1.0, 87.0, None, "Key"),
            _Candidate(SCOPE_STUDIO, "vndb", 1.0, 200.0, None, "Key"),
        ]
        best_tie = agg._pick_best_candidate(tie_cands, SCOPE_AUTO)
        self.assertIsNotNone(best_tie)
        self.assertEqual(best_tie.dimension, SCOPE_STUDIO)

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
            "v1", rows, {}, hide_spoilers=True, main_only=True, max_characters=8, pinned_char_id=None
        )
        self.assertEqual(len(chars), 2)


class TestPluginFlow(unittest.IsolatedAsyncioTestCase):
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

    async def test_qq_forward_format_and_nsfw_filter_and_llm_translate(self):
        llm_json = json.dumps(
            {
                "summary": "穗织是一座群山环绕的温泉乡，以神刀丛雨丸闻名。",
                "c0": "穗织神社的巫女姬，总是努力装作冷静沉稳。",
            },
            ensure_ascii=False,
        )
        ctx = Context(llm_reply=llm_json)
        plugin = JimiGalgamePlugin(ctx, {})
        sample_result = LookupResult(
            match_type=MATCH_STUDIO,
            matched_label="柚子社",
            work=self._sample_work(english=True),
            other_studio_works=(
                RelatedWork(title="魔女的夜宴", release_date="2015-02-27"),
                RelatedWork(title="RIDDLE JOKER", release_date="2018-03-30"),
            ),
        )
        fake_png = b"\x89PNG\r\n\x1a\n" + b"\x00" * 32

        plugin.aggregator.lookup = AsyncMock(return_value=sample_result)
        plugin.aggregator.download_image = AsyncMock(return_value=fake_png)

        event = AstrMessageEvent("/gal 柚子社", platform="aiocqhttp", self_id="88888")
        replies = [item async for item in plugin.gal_query(event)]
        self.assertEqual(replies, [])
        self.assertEqual(len(event.sent_chains), 1)
        self.assertEqual(ctx.llm_calls, 1)

        nodes_comp = event.sent_chains[0].chain[0]
        self.assertIsInstance(nodes_comp, Nodes)
        nodes = nodes_comp.nodes
        # 1 条作品信息 + 1 条宣传图 + 2 条角色介绍（一个角色一条消息）
        self.assertEqual(len(nodes), 4)

        # 第 1 条：作品信息 + 社团其他代表作 + 已翻译中文剧情简介
        first_text = nodes[0].content[0].text
        self.assertIn("《千恋＊万花》", first_text)
        self.assertIn("魔女的夜宴(2015)", first_text)
        self.assertIn("穗织是一座群山环绕的温泉乡", first_text)

        # 第 2 条：作品宣传图
        self.assertIsInstance(nodes[1].content[1], Image)

        # 第 3 条：朝武芳乃（安全立绘 + 翻译后的简介 + 角色名作发送者）
        self.assertEqual(nodes[2].name, "朝武芳乃")
        self.assertIn("穗织神社的巫女姬", nodes[2].content[0].text)
        self.assertIsInstance(nodes[2].content[1], Image)

        # 第 4 条：常陆茉子（标记为 NSFW 立绘 -> 过滤掉图片但保留文字）
        self.assertEqual(nodes[3].name, "常陆茉子")
        self.assertEqual(len(nodes[3].content), 1)
        self.assertIn("立绘已按安全设置过滤", nodes[3].content[0].text)

        await plugin.terminate()

    async def test_fallback_when_non_qq_or_forward_fails(self):
        plugin = JimiGalgamePlugin(Context(), {"source": {"enable_llm_translate": False}})
        sample_result = LookupResult(
            match_type=MATCH_CHARACTER,
            matched_label="朝武芳乃",
            work=self._sample_work(english=False),
        )
        fake_png = b"\x89PNG\r\n\x1a\n" + b"\x00" * 32
        plugin.aggregator.lookup = AsyncMock(return_value=sample_result)
        plugin.aggregator.download_image = AsyncMock(return_value=fake_png)

        # QQ 合并转发失败时自动降级为普通图文消息
        event = AstrMessageEvent("/gal 朝武芳乃", platform="aiocqhttp")
        event.fail_send = True
        replies = [item async for item in plugin.gal_query(event)]
        self.assertEqual(len(replies), 1)
        self.assertEqual(replies[0][0], "chain")
        self.assertIsInstance(replies[0][1][0], Plain)
        self.assertIn("通过角色「朝武芳乃」定位", replies[0][1][0].text)

        await plugin.terminate()

    async def test_studio_list_mode_and_empty_and_error(self):
        plugin = JimiGalgamePlugin(
            Context(),
            {
                "source": {"enable_llm_translate": False},
                "search": {"studio_query_mode": "list"},
            },
        )
        # 空参数返回帮助
        ev_help = AstrMessageEvent("/gal")
        res_help = [item async for item in plugin.gal_query(ev_help)]
        self.assertIn("用法：/gal", res_help[0][1])

        # 上游报错返回友好提示
        plugin.aggregator.lookup = AsyncMock(side_effect=SourceError("timeout"))
        ev_err = AstrMessageEvent("/gal 千恋万花")
        res_err = [item async for item in plugin.gal_query(ev_err)]
        self.assertIn("暂时无法连接", res_err[0][1])

        # 社团列表模式
        studio = StudioInfo(
            name="柚子社",
            original_name="ゆずソフト",
            description="日本知名萌系 Galgame 制作社团。",
            source_url="https://vndb.org/p98",
            source="VNDB",
            works=(
                RelatedWork(title="魔女的夜宴", release_date="2015-02-27", rating=7.8),
                RelatedWork(title="千恋＊万花", release_date="2016-07-29", rating=7.6),
            ),
        )
        plugin.aggregator.lookup = AsyncMock(
            return_value=LookupResult(
                match_type=MATCH_STUDIO_LIST, matched_label="柚子社", studio=studio
            )
        )
        ev_list = AstrMessageEvent("/gal 社团 柚子社", platform="aiocqhttp")
        res_list = [item async for item in plugin.gal_query(ev_list)]
        self.assertEqual(res_list, [])
        self.assertEqual(len(ev_list.sent_chains[0].chain[0].nodes), 3)

        await plugin.terminate()

    async def test_ymgal_and_bangumi_single_protagonist_include_heroines(self):
        # 回归测试：月幕中仅男主标为 characterPosition=1、其余女主标为 2 时，仍返回所有主要角色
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
        self.assertEqual(
            [c.name for c in ym_chars],
            ["有地将臣", "朝武芳乃", "常陆茉子", "丛雨"],
        )
        self.assertEqual(ym_chars[0].role, "主角")
        self.assertEqual(ym_chars[1].role, "主要角色")

        # 回归测试：Bangumi 仅 1 人标为「主角」时自动补足后续角色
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


if __name__ == "__main__":
    unittest.main()
