from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass

SOURCE_STRATEGIES = ("auto", "ymgal", "bangumi", "vndb")
STUDIO_WORK_SORTS = ("top_rated", "latest")


def _group(config: Mapping, name: str) -> Mapping:
    value = config.get(name)
    return value if isinstance(value, Mapping) else {}


def _choice(group: Mapping, key: str, default: str, options: tuple[str, ...]) -> str:
    value = group.get(key)
    return value if value in options else default


def _integer(
    group: Mapping, key: str, default: int, minimum: int, maximum: int
) -> int:
    value = group.get(key)
    return min(max(value, minimum), maximum) if type(value) is int else default


def _flag(group: Mapping, key: str, default: bool = True) -> bool:
    value = group.get(key)
    return value if isinstance(value, bool) else default


def _text(group: Mapping, key: str, default: str = "") -> str:
    value = group.get(key)
    if isinstance(value, str):
        cleaned = value.strip()
        return cleaned if cleaned else default
    return default


@dataclass(frozen=True)
class Settings:
    # 数据源与网络
    source_strategy: str = "auto"
    bangumi_access_token: str = ""
    bangumi_api_base: str = "https://api.bgm.tv/v0"
    ymgal_client_id: str = "ymgal"
    ymgal_client_secret: str = "luna0327"
    proxy: str = ""
    request_timeout: int = 15
    enable_llm_translate: bool = True

    # 查询与匹配
    studio_work_sort: str = "top_rated"
    studio_max_works: int = 10
    character_max_results: int = 5
    character_max_works: int = 5
    main_characters_only: bool = True
    max_characters: int = 8
    max_summary_length: int = 500
    max_character_bio_length: int = 300

    # 消息与安全
    qq_forward: bool = True
    include_cover_image: bool = True
    include_character_images: bool = True
    filter_nsfw_images: bool = True
    hide_spoilers: bool = True
    include_source_link: bool = True
    use_character_name_as_sender: bool = True

    # 缓存与并发
    query_ttl_minutes: int = 60
    image_ttl_minutes: int = 1440
    image_max_entries: int = 128
    image_max_mib: int = 32
    concurrency: int = 2

    @classmethod
    def from_config(cls, config: object) -> Settings:
        mapping = config if isinstance(config, Mapping) else {}
        defaults = cls()
        source = _group(mapping, "source")
        search = _group(mapping, "search")
        display = _group(mapping, "display")
        cache = _group(mapping, "cache")

        # 向下兼容旧版配置项 studio_query_mode
        legacy_sort = (
            "latest"
            if search.get("studio_query_mode") == "latest"
            else defaults.studio_work_sort
        )
        studio_work_sort = _choice(
            search, "studio_work_sort", legacy_sort, STUDIO_WORK_SORTS
        )

        return cls(
            source_strategy=_choice(
                source, "strategy", defaults.source_strategy, SOURCE_STRATEGIES
            ),
            bangumi_access_token=_text(source, "bangumi_access_token"),
            bangumi_api_base=_text(
                source, "bangumi_api_base", defaults.bangumi_api_base
            ),
            ymgal_client_id=_text(
                source, "ymgal_client_id", defaults.ymgal_client_id
            ),
            ymgal_client_secret=_text(
                source, "ymgal_client_secret", defaults.ymgal_client_secret
            ),
            proxy=_text(source, "proxy"),
            request_timeout=_integer(
                source, "request_timeout", defaults.request_timeout, 5, 60
            ),
            enable_llm_translate=_flag(
                source, "enable_llm_translate", defaults.enable_llm_translate
            ),
            studio_work_sort=studio_work_sort,
            studio_max_works=_integer(
                search, "studio_max_works", defaults.studio_max_works, 1, 20
            ),
            character_max_results=_integer(
                search, "character_max_results", defaults.character_max_results, 1, 10
            ),
            character_max_works=_integer(
                search, "character_max_works", defaults.character_max_works, 1, 15
            ),
            main_characters_only=_flag(
                search, "main_characters_only", defaults.main_characters_only
            ),
            max_characters=_integer(
                search, "max_characters", defaults.max_characters, 0, 20
            ),
            max_summary_length=_integer(
                search, "max_summary_length", defaults.max_summary_length, 100, 2000
            ),
            max_character_bio_length=_integer(
                search,
                "max_character_bio_length",
                defaults.max_character_bio_length,
                60,
                1000,
            ),
            qq_forward=_flag(display, "qq_forward", defaults.qq_forward),
            include_cover_image=_flag(
                display, "include_cover_image", defaults.include_cover_image
            ),
            include_character_images=_flag(
                display, "include_character_images", defaults.include_character_images
            ),
            filter_nsfw_images=_flag(
                display, "filter_nsfw_images", defaults.filter_nsfw_images
            ),
            hide_spoilers=_flag(display, "hide_spoilers", defaults.hide_spoilers),
            include_source_link=_flag(
                display, "include_source_link", defaults.include_source_link
            ),
            use_character_name_as_sender=_flag(
                display,
                "use_character_name_as_sender",
                defaults.use_character_name_as_sender,
            ),
            query_ttl_minutes=_integer(
                cache, "query_ttl_minutes", defaults.query_ttl_minutes, 0, 1440
            ),
            image_ttl_minutes=_integer(
                cache, "image_ttl_minutes", defaults.image_ttl_minutes, 0, 10080
            ),
            image_max_entries=_integer(
                cache, "image_max_entries", defaults.image_max_entries, 0, 512
            ),
            image_max_mib=_integer(
                cache, "image_max_mib", defaults.image_max_mib, 0, 128
            ),
            concurrency=_integer(cache, "concurrency", defaults.concurrency, 1, 8),
        )
