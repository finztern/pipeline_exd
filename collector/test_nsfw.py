"""Самопроверка NSFW-фильтра collector без docker: python3 test_nsfw.py"""
import asyncio
import os
import sys
import time
from datetime import datetime, timedelta, timezone

os.environ.update({"LANG_FILTER": "", "URL_DEDUP_MODE": "off", "TRANSLATE": "false", "NSFW_LOOKUP_TIMEOUT_SECONDS": "2"})
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import aiohttp                       # noqa: E402
from aiohttp import web              # noqa: E402
import collector as c                # noqa: E402

CALLS: list = []


async def about(request: web.Request):
    sub = request.match_info["sub"]
    CALLS.append(sub)
    await asyncio.sleep(0.05)
    if sub == "sfw":
        return web.json_response({"data": {"over18": False, "subreddit_type": "public"}})
    if sub == "nsfw":
        return web.json_response({"data": {"over18": True, "subreddit_type": "public"}})
    if sub == "quarantined":
        return web.json_response({"data": {"over18": False, "quarantine": True}})
    if sub == "priv":
        return web.json_response({"reason": "private", "message": "Forbidden", "error": 403}, status=403)
    if sub == "limited":
        return web.json_response({}, status=429, headers={"Retry-After": "2"})
    return web.json_response({"error": 500}, status=500)


def mk(i, sub, **extra):
    now = datetime.now(timezone.utc) - timedelta(minutes=1)
    d = {"content": f"some reasonably long comment text number {i}", "created_at": now.strftime("%Y-%m-%dT%H:%M:%S.%fZ"),
         "domain": "reddit.com", "url": f"https://www.reddit.com/r/{sub}/comments/p{i}/t/c{i}/", "external_id": f"t1_{sub}{i}",
         "author": "bob"}
    d.update(extra)
    return d


async def main():
    app = web.Application()
    app.router.add_get("/r/{sub}/about.json", about)
    runner = web.AppRunner(app)
    await runner.setup()
    site = web.TCPSite(runner, "127.0.0.1", 0)
    await site.start()
    port = site._server.sockets[0].getsockname()[1]
    c.NSFW_ABOUT_URL = f"http://127.0.0.1:{port}/r/{{sub}}/about.json"
    c.NSFW_PROXY = ""
    c._session = aiohttp.ClientSession()
    forwarded = []

    async def fake_forward(item):
        forwarded.append(item)
        return True

    c.forward_to_upipe = fake_forward

    # обычный сабреддит: пропускаем, created_at без миллисекунд
    assert await c._process_item(mk(1, "sfw")) == "OK"
    assert forwarded[-1]["created_at"].endswith("Z") and "." not in forwarded[-1]["created_at"], forwarded[-1]["created_at"]
    # NSFW, закрытый, карантинный
    assert await c._process_item(mk(2, "nsfw")) == "filtered_nsfw"
    assert await c._process_item(mk(3, "priv")) == "filtered_nsfw"
    assert await c._process_item(mk(4, "quarantined")) == "filtered_nsfw"
    # кэш: повторные элементы известных сабреддитов запросов не делают
    CALLS.clear()
    for i in range(10, 15):
        assert await c._process_item(mk(i, "nsfw")) == "filtered_nsfw"
        assert await c._process_item(mk(i + 100, "sfw")) == "OK"
    assert CALLS == [], CALLS
    # параллельные элементы нового сабреддита = один запрос
    CALLS.clear()
    res = await asyncio.gather(*(c._process_item(mk(200 + i, "newsub")) for i in range(20)))
    assert CALLS == ["newsub"], CALLS                       # 500 -> неизвестно -> по умолчанию pass
    assert set(res) == {"OK"} and c._stats["nsfw_unknown"] >= 20
    # флаг от парсера отбрасывает без запросов
    CALLS.clear()
    assert await c._process_item(mk(300, "zzz", over_18=True)) == "filtered_nsfw"
    assert await c._process_item(mk(301, "zzz", nsfw=True)) == "filtered_nsfw"
    assert CALLS == []
    # режим drop для неизвестных
    c.NSFW_UNKNOWN_ACTION = "drop"
    assert await c._process_item(mk(400, "newsub2")) == "nsfw_unknown"
    c.NSFW_UNKNOWN_ACTION = "pass"
    # 429: пауза, новые сабреддиты не долбят сервер
    CALLS.clear()
    assert await c._process_item(mk(500, "limited")) == "OK"
    n = len(CALLS)
    assert await c._process_item(mk(501, "other1")) == "OK" and len(CALLS) == n, CALLS
    # выключенный фильтр
    c.NSFW_FILTER = False
    CALLS.clear()
    assert await c._process_item(mk(600, "nsfw2", over_18=True)) == "OK" and CALLS == []
    c.NSFW_FILTER = True
    # строковые "false"/"0" — не NSFW, "true" — NSFW
    CALLS.clear()
    assert await c._process_item(mk(640, "sfw", over_18="false")) == "OK"
    assert await c._process_item(mk(641, "sfw", over_18="0")) == "OK"
    assert await c._process_item(mk(642, "sfw", over_18="true")) == "filtered_nsfw"
    # режим skip: Reddit не проверяется (парсеры фильтруют сами), но флаг от парсера всё равно работает
    c.NSFW_REDDIT_MODE = "skip"
    CALLS.clear()
    assert await c._process_item(mk(650, "nsfw")) == "OK" and CALLS == []
    assert await c._process_item(mk(651, "nsfw", over_18=True)) == "filtered_nsfw" and CALLS == []
    c.NSFW_REDDIT_MODE = "check"
    # не reddit — без запросов
    CALLS.clear()
    other = mk(700, "sfw", domain="x.com", url="https://x.com/u/status/700", external_id="700")
    assert await c._process_item(other) == "OK" and CALLS == []
    await c._session.close()
    await runner.cleanup()
    print({k: v for k, v in c._stats.items() if "nsfw" in k})
    print("✔ NSFW-фильтр collector")


asyncio.run(main())
