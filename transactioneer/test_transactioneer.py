"""Самопроверка transactioneer без docker: python3 test_transactioneer.py
Поднимает локальный мок upload API и проверяет валидацию и политику повторов."""
import asyncio
import copy
import os
import random
import sys
import tempfile
import time
from datetime import datetime, timedelta, timezone

import orjson
from aiohttp import ClientSession, web

os.environ.setdefault("MAIN_ADDRESS", "0x" + "ab" * 20)
os.environ.setdefault("SPOOL_DIR", tempfile.mkdtemp())
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import transactioneer as tx  # noqa: E402

EMO = sorted(tx._EMOTIONS)


def good(i=0):
    now = datetime.now(timezone.utc)
    return {
        "item": {
            "raw_content": f"hello world {i} " * 3,
            "translated_content": f"hello world {i} " * 3,
            "created_at": (now - timedelta(minutes=5)).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "domain": "reddit.com",
            "url": f"https://www.reddit.com/r/x/comments/abc{i}/t/def{i}/",
            "language": "en",
            "summary": '{"score":"1","upvote_ratio":"","num_comments":"","communityName":"r/x","data_type":"comment"}',
            "author": "7f3825be9bcba9e0036ffa4873ef4bebc3489dc9",
            "external_id": f"t1_def{i}",
            "external_parent_id": "t3_abc",
            "username": "u",
        },
        "analysis": {
            "classification": {"label": "Sports", "score": 0.9},
            "top_keywords": ["a", "b"],
            "language_score": 1.0,
            "sentiment": -0.4,
            "embedding": [random.random() for _ in range(384)],
            "source_type": "social",
            "emotion": {k: random.random() for k in EMO},
        },
        "collected_at": now.strftime("%Y-%m-%dT%H:%M:%SZ"),
        "collection_client_version": "x",
        "collection_module": "micro",
    }


def reason(mut):
    it = good()
    mut(it)
    return tx._check(it, time.time())


def test_validation():
    assert tx._check(good(), time.time()) is None
    cases = {
        "embedding_const": lambda it: it["analysis"].__setitem__("embedding", [0.0] * 384),
        "embedding_dim": lambda it: it["analysis"].__setitem__("embedding", [0.1] * 383),
        "embedding_type": lambda it: it["analysis"]["embedding"].__setitem__(5, None),
        "summary_type": lambda it: it["item"].__setitem__("summary", {"score": 1}),
        "summary_json": lambda it: it["item"].__setitem__("summary", "not json"),
        "label": lambda it: it["analysis"]["classification"].__setitem__("label", "Sport"),
        "created_at_old": lambda it: it["item"].__setitem__("created_at", "2020-01-01T00:00:00Z"),
        "created_at_future": lambda it: it["item"].__setitem__(
            "created_at", (datetime.now(timezone.utc) + timedelta(hours=2)).strftime("%Y-%m-%dT%H:%M:%SZ")),
        "created_at_tz": lambda it: it["item"].__setitem__("created_at", "2026-11-28T13:23:00"),
        "created_at": lambda it: it["item"].__setitem__("created_at", "вчера"),
        "external_id": lambda it: it["item"].__setitem__("external_id", ""),
        "raw_content": lambda it: it["item"].__setitem__("raw_content", "   "),
        "translated_content": lambda it: it["item"].__setitem__("translated_content", ""),
        "url": lambda it: it["item"].__setitem__("url", "reddit.com/x"),
        "language": lambda it: it["item"].__setitem__("language", "eng1"),
        "source_type": lambda it: it["analysis"].__setitem__("source_type", "blog"),
        "emotion": lambda it: it["analysis"]["emotion"].pop("joy"),
        "sentiment": lambda it: it["analysis"].__setitem__("sentiment", 1.5),
        "bad_shape": lambda it: it.pop("analysis"),
        "emotion_value": lambda it: it["analysis"]["emotion"].__setitem__("joy", 1.7),
    }
    for want, mut in cases.items():
        got = reason(mut)
        assert got == want, (want, got)

    # починка необязательных полей: пустой author/picture/parent_id и platform убираются, элемент проходит
    it = good()
    it["item"].update({"author": "", "picture": "ftp://x", "platform": "reddit"})
    assert tx._check(it, time.time()) is None
    assert not {"author", "picture", "platform"} & it["item"].keys()
    # пост: пустой/отсутствующий родитель -> явный null (как в примерах гайда)
    post = good(7)
    post["item"].update({"external_id": "t3_def7", "external_parent_id": ""})
    assert tx._check(post, time.time()) is None and post["item"]["external_parent_id"] is None
    post = good(8)
    post["item"].update({"external_id": "t3_def8"}); del post["item"]["external_parent_id"]
    assert tx._check(post, time.time()) is None and post["item"]["external_parent_id"] is None
    it = good()
    it["item"]["author"] = "ВасяПупкин"        # не SHA1 — иначе сервер отклонит весь батч
    assert tx._check(it, time.time()) is None and "author" not in it["item"]

    # платформенные правила: по умолчанию предупреждение, элемент проходит; в режиме drop — отбрасывается
    plat = {
        "url_domain": lambda it: it["item"].__setitem__("url", "https://www.example.org/r/x/comments/abc0/t/def0/"),
        "reddit_external_id": lambda it: it["item"].__setitem__("external_id", "t9_def0"),
        "reddit_comment_parent": lambda it: it["item"].__setitem__("external_parent_id", ""),
        "reddit_post_parent": lambda it: it["item"].update({"external_id": "t3_def0", "external_parent_id": "t3_abc"}),
    }
    for want, mut in plat.items():
        it = good(); mut(it)
        assert tx._check(it, time.time()) is None, want                   # жёсткие правила не трогают
        assert tx._platform_check(it["item"]) == want, (want, tx._platform_check(it["item"]))
        tx.VALIDATE_PLATFORM = "warn"; tx._vwarn.clear()
        assert len(tx.validate_batch([it])) == 1 and tx._vwarn[want] == 1    # warn: проходит
        tx.VALIDATE_PLATFORM = "drop"
        it2 = good(); mut(it2)
        assert len(tx.validate_batch([it2])) == 0                             # drop: отброшен
    tx.VALIDATE_PLATFORM = "warn"
    # нестандартные домены (threads.net vs threads.com, mastodon) проходят
    it = good(); it["item"].update({"domain": "threads.net", "url": "https://www.threads.com/@a/post/xyz", "external_id": "xyz"})
    del it["item"]["external_parent_id"]
    assert len(tx.validate_batch([it])) == 1
    # дубль внутри батча
    a, b = good(1), good(1)
    assert len(tx.validate_batch([a, b, good(2)])) == 2
    print("✔ валидация")


def bench_validation():
    batch = [good(i) for i in range(100)]
    t = time.perf_counter()
    for _ in range(200):
        tx.validate_batch(copy.deepcopy(batch) if False else batch)
    ms = (time.perf_counter() - t) / 200 * 1000
    print(f"  валидация 100 элементов: {ms:.2f} мс")


class FakeRoute:
    name = "fake"

    def __init__(self, session):
        self.session = session

    def request(self, method, url, **kw):
        return self.session.request(method, url, **kw)


class FakeRoutes:
    def __init__(self, route):
        self.route, self.failures, self.successes = route, 0, 0

    def pick(self):
        return self.route

    def report_failure(self, r):
        self.failures += 1

    def report_success(self, r):
        self.successes += 1


async def run_scenario(script):
    """script: список ответов (status, body[, headers]) по порядку запросов."""
    seen = []

    async def handler(request: web.Request):
        form = await request.post()
        env = orjson.loads(form["file"].file.read())
        assert request.headers["MAIN_ADDRESS"] == tx.MAIN_ADDRESS
        assert env["kind"] == "SPOTTING"
        seen.append(len(env["items"]))
        status, body, *h = script[min(len(seen) - 1, len(script) - 1)]
        if status == 200:
            n = len(env["items"])
            body = {"status": "ok", "file_id": "f", "filtered_items": n, "rejected_items": 0, "duplicate_items": 0,
                    "processing_time_ms": 1}
        return web.json_response(body, status=status, headers=(h[0] if h else {}))

    app = web.Application()
    app.router.add_post("/v1/upload", handler)
    runner = web.AppRunner(app)
    await runner.setup()
    site = web.TCPSite(runner, "127.0.0.1", 0)
    await site.start()
    port = site._server.sockets[0].getsockname()[1]
    tx.UPLOAD_API_URL = f"http://127.0.0.1:{port}/v1/upload"
    tx._stop_reason = ""
    for k in tx._stats:
        tx._stats[k] = 0
    async with ClientSession() as s:
        tx.routes = FakeRoutes(FakeRoute(s))
        for f in tx.spool.files():
            tx.spool.remove(f)
        await tx._send_chunk([tx.make_item(good(i)) for i in range(4)])
    await runner.cleanup()
    return seen, tx.routes, dict(tx._stats)


def dom_item(i, domain):
    it = good(i)
    it["item"].update({"domain": domain, "url": f"https://www.{domain}/post/{i}", "external_id": f"id{i}"})
    it["item"].pop("external_parent_id", None)
    return it


async def test_reject_probe():
    """Сервер отклоняет элементы с external_id на «bad»; проба должна назвать именно их."""
    async def handler(request: web.Request):
        env = orjson.loads((await request.post())["file"].file.read())
        rej = sum(1 for i in env["items"] if i["item"]["external_id"].endswith("bad"))
        return web.json_response({"status": "ok", "file_id": "f", "filtered_items": len(env["items"]) - rej,
                                  "rejected_items": rej, "duplicate_items": 0, "processing_time_ms": 1})

    app = web.Application()
    app.router.add_post("/v1/upload", handler)
    runner = web.AppRunner(app)
    await runner.setup()
    site = web.TCPSite(runner, "127.0.0.1", 0)
    await site.start()
    tx.UPLOAD_API_URL = f"http://127.0.0.1:{site._server.sockets[0].getsockname()[1]}/v1/upload"
    tx._stop_reason = ""
    tx._probe_left = 1
    items = [good(i) for i in range(10)]
    items[3]["item"]["external_id"] = "t1_x3bad"
    items[8]["item"]["external_id"] = "t1_x8bad"
    async with ClientSession() as s:
        tx.routes = FakeRoutes(FakeRoute(s))
        found = await tx._find_rejected([tx.make_item(i) for i in items])
        assert [i.eid for i in found] == ["t1_x3bad", "t1_x8bad"], found
    await runner.cleanup()
    row = orjson.loads(tx._probe_row(tx.make_item(good())))
    assert "embedding" not in row["analysis"] and row["item"]["external_id"], row
    print("✔ проба: находит отклонённые элементы, в файл эмбеддинги не попадают")


async def test_classify():
    """Сервер: «dup» в external_id — дубль, «bad» — отклонён, остальное принято."""
    async def handler(request: web.Request):
        env = orjson.loads((await request.post())["file"].file.read())
        ids = [i["item"]["external_id"] for i in env["items"]]
        dup = sum(x.endswith("dup") for x in ids)
        rej = sum(x.endswith("bad") for x in ids)
        return web.json_response({"status": "ok", "file_id": "f", "filtered_items": len(ids) - dup - rej,
                                  "rejected_items": rej, "duplicate_items": dup, "processing_time_ms": 1})

    app = web.Application()
    app.router.add_post("/v1/upload", handler)
    runner = web.AppRunner(app)
    await runner.setup()
    site = web.TCPSite(runner, "127.0.0.1", 0)
    await site.start()
    tx.UPLOAD_API_URL = f"http://127.0.0.1:{site._server.sockets[0].getsockname()[1]}/v1/upload"
    tx._stop_reason = ""
    for f in ("classified.log",):
        try:
            os.remove(os.path.join(tx.SPOOL_DIR, f))
        except OSError:
            pass
    items = [good(i) for i in range(6)]
    items[1]["item"]["external_id"] = "t1_1dup"
    items[2]["item"]["external_id"] = "t1_2bad"
    tx._classify_left = 4
    async with ClientSession() as s:
        tx.routes = FakeRoutes(FakeRoute(s))
        await tx._classify_send([tx.make_item(i) for i in items])
    rows = [orjson.loads(x) for x in open(os.path.join(tx.SPOOL_DIR, "classified.log"), "rb").read().splitlines()]
    got = sorted((r["item"]["external_id"], r["status"]) for r in rows)
    assert len(rows) == 4 and tx._classify_left == 0, got
    assert ("t1_1dup", "duplicate") in got and ("t1_2bad", "rejected") in got, got
    assert sum(st == "accepted" for _, st in got) == 2 and all("embedding" not in r["analysis"] for r in rows), got
    await runner.cleanup()
    print("✔ классификация: принят / дубль / отклонён по каждому элементу")


def test_sample():
    tx._sample_left, tx.SAMPLE_LANG, tx.SAMPLE_DOMAIN = 2, "ru", ""
    for f in tx.spool.files():
        tx.spool.remove(f)
    a, b = good(1), good(2)
    a["item"]["language"], b["item"]["language"] = "ru", "en"
    tx._sample([b, a, dict(a), dict(a)])
    import os
    rows = [orjson.loads(x) for x in open(os.path.join(tx.SPOOL_DIR, "sample.log"), "rb").read().splitlines()]
    assert len(rows) == 2 and all(r["item"]["language"] == "ru" and "embedding" not in r["analysis"] for r in rows), rows
    assert tx._sample_left == 0
    tx.SAMPLE_LANG = ""
    print("✔ дамп: фильтр по языку, лимит, без эмбеддингов")


def test_queue():
    def mk(n, domain, start=0):
        return [tx.make_item(dom_item(start + i, domain)) for i in range(n)]

    tx.UPLOAD_SPLIT, tx.UPLOAD_MAX_ITEMS = "domain", 100
    q = tx.SendQueue()
    q.put(mk(150, "reddit.com") + mk(2, "vk.com", 500))
    q.put(mk(3, "vk.com", 600))
    got = []
    while q.size:
        got.append([(i.domain, i.eid) for i in q.take()])
    assert [len(c) for c in got] == [100, 5, 50], got            # vk слился из двух батчей и не ждал весь reddit
    assert all(len({d for d, _ in c}) == 1 for c in got)
    tx.UPLOAD_SPLIT = "none"
    q.put(mk(3, "a.com") + mk(3, "b.com", 10))
    assert len(q.take()) == 6 and q.take() == []
    tx.UPLOAD_SPLIT = "domain"
    print("✔ очередь: группы по доменам, слияние, лимит, справедливость")


async def test_commit_dedup_and_shutdown():
    from aiohttp.test_utils import TestClient, TestServer

    async def hang(items, main_address):
        await asyncio.sleep(60)

    orig, tx.upload_to_api = tx.upload_to_api, hang
    tx._recent.clear()
    tx._stop_reason = ""
    for f in tx.spool.files():
        tx.spool.remove(f)
    for k in tx._stats:
        tx._stats[k] = 0
    app = web.Application(client_max_size=500 * 1024 * 1024)
    app.router.add_post("/commit", tx.handle_commit)
    client = TestClient(TestServer(app))
    await client.start_server()
    tx._queue = tx.SendQueue()
    tx.start_workers()
    batch = [good(i) for i in range(250)] + [dict(good(999), analysis={"x": 1})]
    assert (await client.post("/commit", data=orjson.dumps(batch))).status == 200
    assert (await client.post("/commit", data=orjson.dumps(batch[:10]))).status == 200
    assert tx._stats["items_dup_recent"] == 10 and tx._stats["items_dropped_validation"] == 1
    assert (await client.post("/commit", data=b"{bad")).status == 400
    assert (await client.post("/commit", data=b"{}")).status == 400
    await tx.stop_workers(0.1)
    saved = sum(len(tx.spool.load(f)) for f in tx.spool.files())
    assert saved == 250 and tx._stats["items_lost"] == 0, saved   # при остановке ничего не пропало
    await client.close()
    tx.upload_to_api = orig
    print("✔ /commit: отброс битых, дедуп между батчами, при остановке всё на диске")


def test_failsafe():
    tx.VALIDATE_FAILSAFE, tx.FAILSAFE_WINDOW, tx.FAILSAFE_RATIO, tx.FAILSAFE_BYPASS_S = True, 50, 0.9, 30
    tx._win_n = tx._win_drop = 0; tx._bypass_until = 0.0
    bad = []
    for i in range(50):
        it = good(i); it["analysis"]["embedding"] = [0.0] * 384
        bad.append(it)
    assert tx.validate_batch(bad) == []                      # окно набралось: всё отброшено, предохранитель сработал
    assert tx._bypass_until > time.monotonic()
    pas = tx.validate_batch([good(900)] + [dict(b) for b in bad[:3]])
    assert len(pas) == 4                                     # в режиме bypass элементы идут как раньше
    assert tx._validation_snapshot()["bypass_active"] is True
    tx._bypass_until = 0.0                                   # окончание bypass: валидация снова работает
    assert len(tx.validate_batch([good(901), bad[0]])) == 1
    # доля ниже порога — предохранитель не трогаем
    tx._win_n = tx._win_drop = 0
    mix = [good(1000 + i) for i in range(40)] + bad[:10]
    assert len(tx.validate_batch(mix)) == 40 and tx._bypass_until == 0.0
    print("✔ предохранитель валидации")


async def test_upload():
    tx._backoff = lambda attempt: 0.01
    ok = (200, None)

    tx._dom_out.clear()
    seen, r, st = await run_scenario([ok])
    assert list(tx._dom_out.values()) == [[4, 4, 0, 0]], tx._dom_out
    assert seen == [4] and st["uploads_success"] == 1

    seen, r, st = await run_scenario([(400, {"error": "bad request"})])
    assert seen == [4] and st["uploads_failed"] == 1 and st["items_lost"] == 4, seen      # 400 не повторяем

    seen, r, st = await run_scenario([(422, {"error": "Field required"})])
    assert seen == [4], seen

    seen, r, st = await run_scenario([(500, {"error": "Internal server error"}), ok])
    assert seen == [4, 4] and st["uploads_success"] == 1 and r.failures == 1

    seen, r, st = await run_scenario([(429, {"error": "Rate limit exceeded"}, {"Retry-After": "0"}), ok])
    assert seen == [4, 4] and st["uploads_success"] == 1 and r.failures == 0   # 429 — не вина маршрута

    seen, r, st = await run_scenario([(403, {"error": "forbidden by proxy"}), ok])
    assert seen == [4, 4] and st["uploads_success"] == 1          # 403 от прокси: другой маршрут

    seen, r, st = await run_scenario([(403, {"error": "Sorry, you have been blocked"}), ok])
    assert seen == [4, 4] and not tx._stop_reason and st["uploads_success"] == 1, (seen, tx._stop_reason)   # прокси/WAF: другой маршрут

    seen, r, st = await run_scenario([(403, {"error": "main_address is blocked"}), ok])
    assert seen == [4] and tx._stop_reason and st["uploads_failed"] == 1, (seen, tx._stop_reason)
    seen2 = []
    res = await tx.upload_to_api([tx.make_item(good())], tx.MAIN_ADDRESS)         # после блокировки запросов нет
    assert res is None
    tx._stop_reason = ""

    seen, r, st = await run_scenario([(400, {"error": "Invalid multipart body"}), ok])
    assert seen == [4, 4] and st["uploads_success"] == 1           # прокси сломал multipart -> ретрай

    seen, r, st = await run_scenario([(413, {"error": "File too large"}), ok, ok])
    assert seen == [4, 2, 2] and st["uploads_success"] == 2, (seen, st)   # 413 -> делим

    seen, r, st = await run_scenario([(500, {})])
    assert seen == [4, 4, 4] and st["uploads_failed"] == 1 and st["items_spooled"] == 4 and len(tx.spool.files()) == 1

    schema = (400, {"error": "Schema validation failed: x"})
    seen, r, st = await run_scenario([schema, ok, schema, ok, schema])   # ищем плохой элемент, остальные уходят
    assert st["items_accepted"] + st["items_rejected_schema"] == 4 and st["items_accepted"] >= 2, (seen, st)
    print("✔ политика повторов")


if __name__ == "__main__":
    test_validation()
    test_failsafe()
    asyncio.run(test_classify())
    test_sample()
    test_queue()
    asyncio.run(test_reject_probe())
    bench_validation()
    asyncio.run(test_upload())
    asyncio.run(test_commit_dedup_and_shutdown())
    print("ВСЕ ТЕСТЫ ПРОЙДЕНЫ")
