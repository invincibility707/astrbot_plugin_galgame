from __future__ import annotations

import asyncio
from collections import OrderedDict
from time import monotonic
from typing import Awaitable, Callable, Generic, Optional, TypeVar

T = TypeVar("T")


class TTLCache(Generic[T]):
    """有界 TTL + LRU 内存缓存。"""

    def __init__(self, ttl_seconds: float, max_entries: int = 128):
        self._ttl_seconds = max(0.0, ttl_seconds)
        self._max_entries = max(0, max_entries)
        self._entries: OrderedDict[str, tuple[float, T]] = OrderedDict()

    @property
    def enabled(self) -> bool:
        return self._ttl_seconds > 0 and self._max_entries > 0

    def get(self, key: str) -> Optional[T]:
        if not self.enabled:
            return None
        item = self._entries.get(key)
        if item is None:
            return None
        expires_at, value = item
        if monotonic() >= expires_at:
            self._entries.pop(key, None)
            return None
        self._entries.move_to_end(key)
        return value

    def set(self, key: str, value: T) -> None:
        if not self.enabled:
            return
        self._entries[key] = (monotonic() + self._ttl_seconds, value)
        self._entries.move_to_end(key)
        while len(self._entries) > self._max_entries:
            self._entries.popitem(last=False)

    def clear(self) -> None:
        self._entries.clear()


class ImageCache:
    """带张数、总字节数上限与并发去重的图片字节缓存。"""

    def __init__(
        self, ttl_seconds: float, max_entries: int = 128, max_bytes: int = 32 * 1024 * 1024
    ):
        self._ttl_seconds = max(0.0, ttl_seconds)
        self._max_entries = max(0, max_entries)
        self._max_bytes = max(0, max_bytes)
        self._entries: OrderedDict[str, tuple[float, bytes]] = OrderedDict()
        self._total_bytes = 0
        self._inflight: dict[str, asyncio.Future[Optional[bytes]]] = {}

    @property
    def enabled(self) -> bool:
        return (
            self._ttl_seconds > 0
            and self._max_entries > 0
            and self._max_bytes > 0
        )

    def _evict_expired(self, now: float) -> None:
        expired = [k for k, (exp, _) in self._entries.items() if now >= exp]
        for key in expired:
            _, data = self._entries.pop(key)
            self._total_bytes -= len(data)

    def get(self, url: str) -> Optional[bytes]:
        if not self.enabled:
            return None
        item = self._entries.get(url)
        if item is None:
            return None
        expires_at, data = item
        if monotonic() >= expires_at:
            self._entries.pop(url, None)
            self._total_bytes -= len(data)
            return None
        self._entries.move_to_end(url)
        return data

    def put(self, url: str, data: bytes) -> None:
        if not self.enabled or not data or len(data) > self._max_bytes:
            return
        now = monotonic()
        self._evict_expired(now)
        existing = self._entries.pop(url, None)
        if existing is not None:
            self._total_bytes -= len(existing[1])
        self._entries[url] = (now + self._ttl_seconds, data)
        self._entries.move_to_end(url)
        self._total_bytes += len(data)
        while (
            len(self._entries) > self._max_entries
            or self._total_bytes > self._max_bytes
        ):
            _, (_, evicted) = self._entries.popitem(last=False)
            self._total_bytes -= len(evicted)

    async def get_or_fetch(
        self, url: str, fetcher: Callable[[str], Awaitable[Optional[bytes]]]
    ) -> Optional[bytes]:
        cached = self.get(url)
        if cached is not None:
            return cached

        inflight = self._inflight.get(url)
        if inflight is not None:
            return await asyncio.shield(inflight)

        loop = asyncio.get_running_loop()
        future: asyncio.Future[Optional[bytes]] = loop.create_future()
        self._inflight[url] = future
        try:
            data = await fetcher(url)
            if data:
                self.put(url, data)
            if not future.done():
                future.set_result(data)
            return data
        except BaseException as exc:
            if not future.done():
                future.set_exception(exc)
            raise
        finally:
            self._inflight.pop(url, None)

    def clear(self) -> None:
        self._entries.clear()
        self._total_bytes = 0
        for future in self._inflight.values():
            if not future.done():
                future.cancel()
        self._inflight.clear()
