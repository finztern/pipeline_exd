"""Пул GPU-переводчиков: выбор узла по нагрузке и отказоустойчивость.

Один и тот же файл лежит в collector/ и upipe/ (образы собираются отдельно), держать копии одинаковыми.
GPU_TRANSLATOR_URL может содержать несколько адресов через запятую: http://translator_gpu:8004/,http://192.168.0.5:8004/

Как выбирается узел: для каждого считается оценка времени разгрузки очереди
    (backlog узла + отправленное нами с момента последнего опроса + 1) / оценка_производительности,
побеждает меньшая. Производительность берётся из /stats самого переводчика: inflight * средний батч / время батча.
Быстрая карта получает пропорционально больше, медленная не простаивает, а выключенный узел исчезает из выбора
сам и возвращается, когда /health снова отвечает.
"""
import asyncio
import random
import time
from urllib.parse import urljoin

import aiohttp

DEFAULT_CAP = 50.0        # items/s, пока у узла нет статистики
MIN_CAP, MAX_CAP = 5.0, 2000.0


def parse_urls(raw: str) -> list:
    urls = []
    for part in (raw or "").replace(";", ",").replace(" ", ",").split(","):
        part = part.strip()
        if part and part not in urls:
            urls.append(part)
    return urls


class Node:
    def __init__(self, url: str):
        self.url = url
        self.health_url = urljoin(url, "health")
        self.stats_url = urljoin(url, "stats")
        self.ok = False
        self.queue = 0
        self.qmax = 1
        self.backlog = 0
        self.installed = frozenset()
        self.cap = DEFAULT_CAP
        self.sent_local = 0        # отправлено после последнего опроса (в backlog узла ещё не видно)
        self.sent_total = 0
        self.failed_total = 0
        self.down_until = 0.0
        self.next_poll = 0.0

    @property
    def fill(self) -> float:
        return self.queue / max(1, self.qmax)

    def score(self) -> float:
        return (self.backlog + self.sent_local + 1) / max(MIN_CAP, self.cap)


class GpuPool:
    def __init__(self, raw_urls: str, retry_s: float = 2.0, down_poll_s: float = 5.0, installed_fn=None, log=None):
        self.nodes = [Node(u) for u in parse_urls(raw_urls)]
        self.retry_s = retry_s
        self.down_poll_s = down_poll_s
        self._installed_fn = installed_fn or (lambda langs: frozenset(langs))
        self._log = log

    @property
    def enabled(self) -> bool:
        return bool(self.nodes)

    def _say(self, level: str, msg: str):
        if self._log:
            getattr(self._log, level)(msg)

    # ---- состояние ----
    def usable(self, lang=None) -> list:
        now = time.monotonic()
        return [n for n in self.nodes
                if n.ok and now >= n.down_until and (lang is None or not n.installed or lang in n.installed)]

    def available(self) -> bool:
        return bool(self.usable())

    def any_ok(self) -> bool:
        return any(n.ok for n in self.nodes)

    def installed(self) -> frozenset:
        s = set()
        for n in self.nodes:
            if n.ok:
                s |= n.installed
        return frozenset(s)

    def best_fill(self) -> float:
        fills = [n.fill for n in self.nodes if n.ok]
        return min(fills) if fills else 1.0

    def qmax(self) -> int:
        return max([n.qmax for n in self.nodes if n.ok] or [1])

    def qmax_total(self) -> int:
        return sum(n.qmax for n in self.nodes if n.ok) or 1

    def candidates(self, lang=None) -> list:
        c = self.usable(lang)
        c.sort(key=lambda n: (n.score(), random.random()))
        return c

    def snapshot(self) -> list:
        return [{"url": n.url, "ok": n.ok, "queue": n.queue, "backlog": n.backlog, "capacity_est": round(n.cap, 1),
                 "fill": round(n.fill, 3), "sent": n.sent_total, "failed": n.failed_total, "langs": len(n.installed)}
                for n in self.nodes]

    # ---- опрос ----
    async def _get_json(self, session, url: str):
        try:
            async with session.get(url, timeout=aiohttp.ClientTimeout(total=2)) as resp:
                if resp.status != 200:
                    return None
                return await resp.json()
        except Exception:
            return None

    async def _poll_node(self, session, n: Node):
        now = time.monotonic()
        if not n.ok and now < n.next_poll:
            return
        h = await self._get_json(session, n.health_url)
        if not (h and h.get("ready")):
            if n.ok:
                self._say("error", f"❌ переводчик недоступен: {n.url}; нагрузка уходит на остальные")
            n.ok = False
            n.next_poll = time.monotonic() + self.down_poll_s
            return
        was_ok = n.ok
        n.ok = True
        n.queue = int(h.get("queue", 0))
        n.qmax = int(h.get("max") or 1)
        n.backlog = int(h.get("backlog", n.queue))
        n.installed = self._installed_fn(h.get("langs") or h.get("opus") or [])
        n.sent_local = 0
        s = await self._get_json(session, n.stats_url)
        if s:
            dt = float(s.get("dt_ema_s") or 0)
            if dt > 0.005:
                cap = float(s.get("inflight") or 2) * max(1.0, float(s.get("avg_batch") or 1.0)) / dt
                n.cap = min(MAX_CAP, max(MIN_CAP, cap))
        if not was_ok:
            self._say("info", f"✅ переводчик доступен: {n.url} ({len(n.installed)} языков)")

    async def poll_once(self, session):
        await asyncio.gather(*(self._poll_node(session, n) for n in self.nodes))

    # ---- отправка ----
    async def post(self, session, data: bytes, lang=None, timeout: float = 3.0) -> str:
        """'ok' — принят (202); 'rejected' — элемент отвергнут (422); 'unavailable' — нет ни одного узла;
        'failed' — узлы были, но не приняли."""
        cands = self.candidates(lang)
        if not cands:
            return "unavailable"
        for n in cands[:2]:
            n.sent_local += 1
            try:
                async with session.post(n.url, data=data, headers={"Content-Type": "application/json"},
                                        timeout=aiohttp.ClientTimeout(total=timeout)) as resp:
                    await resp.read()
                    if resp.status == 202:
                        n.sent_total += 1
                        return "ok"
                    if resp.status == 422:
                        n.sent_local -= 1
                        return "rejected"
            except Exception:
                n.ok = False
                n.next_poll = time.monotonic() + self.down_poll_s
            n.sent_local -= 1
            n.failed_total += 1
            n.down_until = time.monotonic() + self.retry_s
        return "failed"
