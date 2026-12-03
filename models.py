from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional, Tuple

SCOPE_AUTO = "auto"
SCOPE_WORK = "work"
SCOPE_CHARACTER = "character"
SCOPE_STUDIO = "studio"

MATCH_WORK = "work"
MATCH_CHARACTER = "character"
MATCH_STUDIO = "studio"
MATCH_STUDIO_LIST = "studio_list"


class SourceError(Exception):
    """上游 Galgame 数据源访问失败或响应异常。"""


@dataclass(frozen=True)
class ParsedQuery:
    scope: str
    keyword: str


@dataclass(frozen=True)
class GalgameCharacter:
    name: str
    original_name: str = ""
    role: str = ""
    is_main: bool = True
    cv: str = ""
    description: str = ""
    image_url: str = ""
    is_nsfw_image: bool = False
    spoiler_level: int = 0
    source: str = ""


@dataclass(frozen=True)
class RelatedWork:
    title: str
    original_title: str = ""
    release_date: str = ""
    rating: Optional[float] = None
    vote_count: int = 0
    cover_url: str = ""
    is_nsfw_image: bool = False
    source_url: str = ""
    source: str = ""


@dataclass(frozen=True)
class GalgameWork:
    title: str
    original_title: str = ""
    aliases: Tuple[str, ...] = ()
    developer: str = ""
    developer_original: str = ""
    release_date: str = ""
    rating: Optional[float] = None
    vote_count: int = 0
    tags: Tuple[str, ...] = ()
    summary: str = ""
    cover_url: str = ""
    cover_is_nsfw: bool = False
    characters: Tuple[GalgameCharacter, ...] = ()
    sources: Tuple[str, ...] = ()
    source_urls: Tuple[Tuple[str, str], ...] = ()
    restricted: Optional[bool] = None


@dataclass(frozen=True)
class StudioInfo:
    name: str
    original_name: str = ""
    description: str = ""
    source_url: str = ""
    source: str = ""
    works: Tuple[RelatedWork, ...] = ()


@dataclass(frozen=True)
class LookupResult:
    match_type: str
    matched_label: str = ""
    work: Optional[GalgameWork] = None
    studio: Optional[StudioInfo] = None
    other_studio_works: Tuple[RelatedWork, ...] = field(default_factory=tuple)
