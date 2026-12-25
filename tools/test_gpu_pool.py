#!/usr/bin/env python3
"""Проверка пула переводчиков на поддельных узлах: распределение по мощности, отказ и возврат узла, фильтр по языку."""
import asyncio
import filecmp
import os
import socket
import sys

import aiohttp
from aiohttp import web

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "collector"))
from gpu_pool import GpuPool  # noqa: E402


def free_port():
    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    p = s.getsockname()[1]
    s.close()
    return p


class FakeNode:
    def __init__(self, rate, langs=("ru", "es"), qmax=300):
        self.rate, self.langs, self.qmax, self.backlog, self.got = rate, list(langs), qmax, 0.0, 0
        self.port = free_port()
        self.runner = None
        self._drain = None

    @property
    def url(self):
        return f"http://127.0.0.1:{self.port}/"

    async def start(self):
        app = web.Application()
        app.router.add_post("/", self._commit)
        app.router.add_get("/health", self._health)
        app.router.add_get("/stats", self._stats)
        self.runner = web.AppRunner(app)
        await self.runner.setup()
        await web.TCPSite(self.runner, "127.0.0.1", self.port).start()
        self._drain = asyncio.create_task(self._drainer())

    async def stop(self):
        self._drain.cancel()
        await self.runner.cleanup()

    async def _drainer(self):
        while True:
            await asyncio.sleep(0.05)
            self.backlog = max(0.0, self.backlog - self.rate * 0.05)

    async def _commit(self, request):
        await request.read()
        if self.backlog >= self.qmax:
            return web.Response(status=503)
        self.backlog += 1
        self.got += 1
        return web.Response(status=202)

    async def _health(self, request):
        b = int(self.backlog)
        return web.json_response({"ready": True, "queue": b, "backlog": b, "max": self.qmax, "langs": self.langs})

    async def _stats(self, request):
        # производительность = inflight * avg_batch / dt = 2 * (rate * 0.1 / 2) / 0.1 = rate
        return web.json_response({"dt_ema_s": 0.1, "inflight": 2, "avg_batch": self.rate * 0.1 / 2})


async def run_load(pool, session, seconds, rate, lang="ru"):
    t_end = asyncio.get_event_loop().time() + seconds
    res = {"ok": 0, "other": 0}
    interval = 1.0 / rate
    nxt = asyncio.get_event_loop().time()
    tasks = []

    async def one():
        r = await pool.post(session, b"{}", lang)
        res["ok" if r == "ok" else "other"] += 1

    while asyncio.get_event_loop().time() < t_end:
        tasks.append(asyncio.create_task(one()))
        nxt += interval
        await asyncio.sleep(max(0, nxt - asyncio.get_event_loop().time()))
    await asyncio.gather(*tasks)
    return res


async def poller(pool, session, stop):
    while not stop.is_set():
        await pool.poll_once(session)
        await asyncio.sleep(0.5)


async def main():
    assert filecmp.cmp("collector/gpu_pool.py", "upipe/gpu_pool.py", shallow=False), "копии gpu_pool.py разошлись"
    a, b = FakeNode(100), FakeNode(50)
    await a.start()
    await b.start()
    pool = GpuPool(f"{a.url},{b.url}", retry_s=0.5, down_poll_s=1.0)
    stop = asyncio.Event()
    async with aiohttp.ClientSession(connector=aiohttp.TCPConnector(limit=200)) as s:
        pt = asyncio.create_task(poller(pool, s, stop))
        await asyncio.sleep(1.2)
        assert pool.available()

        # 1. распределение по мощности: 100 и 50 items/s, нагрузка 120/s -> доля быстрого около 2/3
        r = await run_load(pool, s, 8, 120)
        share = a.got / max(1, a.got + b.got)
        print(f"  A(100/с)={a.got} B(50/с)={b.got}, доля A {share:.2f}, потерь {r['other']}")
        assert 0.58 <= share <= 0.76 and r["other"] == 0, (share, r)
        print("✔ нагрузка делится пропорционально мощности")

        # 2. выключили B: всё идёт в A, потерь нет
        got_a, got_b = a.got, b.got
        await b.stop()
        await asyncio.sleep(0.2)
        r = await run_load(pool, s, 4, 60)
        assert b.got == got_b and a.got - got_a >= 0.9 * 60 * 4 and r["other"] <= 3, (a.got - got_a, r)
        assert not [n for n in pool.nodes if n.url == b.url][0].ok
        print(f"✔ узел B выключен: все {a.got - got_a} элементов ушли на A, ошибок {r['other']}")

        # 3. B вернулся и снова получает долю
        await b.start()
        got_b = b.got
        await asyncio.sleep(2.0)
        await run_load(pool, s, 4, 60)
        assert b.got - got_b > 30, b.got - got_b
        print(f"✔ узел B вернулся: получил {b.got - got_b}")

        # 4. фильтр по языку: B знает только ru
        a.langs, b.langs = ["ru", "es"], ["ru"]
        await asyncio.sleep(1.2)
        got_b = b.got
        for _ in range(100):
            assert await pool.post(s, b"{}", "es") == "ok"
        assert b.got == got_b
        print("✔ язык, которого нет у узла, на него не отправляется")

        # 5. все недоступны
        await a.stop()
        await b.stop()
        await asyncio.sleep(1.5)
        assert await pool.post(s, b"{}", "ru") in ("unavailable", "failed")
        assert not pool.available()
        print("✔ все узлы недоступны: отправка сразу сообщает об этом")
        stop.set()
        await pt
    print("ВСЕ ТЕСТЫ ПУЛА ПРОЙДЕНЫ")


if __name__ == "__main__":
    asyncio.run(main())
