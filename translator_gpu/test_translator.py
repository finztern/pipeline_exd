"""Самопроверка translator_gpu без GPU/моделей: python3 test_translator.py
ctranslate2/transformers заменены заглушками; проверяется батчинг, счётчики и возврат в upipe."""
import asyncio
import os
import sys
import types

os.environ.update({"GPU_BLOCKING_SYNC": "0", "GPU_BATCH_SIZE": "8", "GPU_MIN_BATCH": "4", "GPU_MAX_WAIT_SECONDS": "0.3",
                   "GPU_INFLIGHT": "2", "GPU_QUEUE_SIZE": "100", "GPU_IDENT_LOG_MAX": "3", "OPUS_LANGS": "none",
                   "NLLB_DISABLE": "1", "OPUS_FALLBACK": "fake/mul-en", "GPU_MAX_TOKENS": "50"})
for name in ("ctranslate2", "transformers", "transformers.models", "transformers.models.m2m_100",
             "transformers.models.m2m_100.modeling_m2m_100"):
    sys.modules[name] = types.ModuleType(name)
sys.modules["transformers"].AutoTokenizer = object
sys.modules["transformers.models.m2m_100"].modeling_m2m_100 = sys.modules["transformers.models.m2m_100.modeling_m2m_100"]
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import time  # noqa: E402
import aiohttp  # noqa: E402
from aiohttp import web  # noqa: E402
from aiohttp.test_utils import TestClient, TestServer  # noqa: E402
import translator_gpu as tg  # noqa: E402


class FakeBackend:
    """translate(): 'SAME' -> перевод совпал с оригиналом, 'LONG' -> None (слишком длинный), остальное -> 'EN: ' + текст"""
    def translate(self, texts, srcs, retry=False):
        time.sleep(0.05)
        self.calls = getattr(self, "calls", []) + [(list(texts), retry)]
        res = []
        for t in texts:
            if "LONG" in t:
                res.append(None)
            elif "RECOVER" in t:
                res.append("EN: " + t if retry else tg._CAPPED)
            elif "CAP" in t:
                res.append(tg._CAPPED)
            else:
                res.append(t if "SAME" in t else "EN: " + t)
        return res


class FakeTr:
    last_kw = {}

    def translate_batch(self, batch, **kw):
        FakeTr.last_kw = dict(kw)
        # первая гипотеза «зациклилась» до лимита, остальные короткие
        lim = kw["max_decoding_length"]
        return [types.SimpleNamespace(hypotheses=[["x"] * (lim if i == 0 else 3)]) for i in range(len(batch))]


class FakeTok:
    def encode(self, text, truncation=True, max_length=0): return list(range(len(text.split())))
    def convert_ids_to_tokens(self, ids): return [str(i) for i in ids]
    def convert_tokens_to_ids(self, toks): return list(range(len(toks)))
    def batch_decode(self, ids, skip_special_tokens=True): return ["t" * max(1, len(i)) for i in ids]


def test_backend_hit_cap():
    be = object.__new__(tg.Backend)
    be.nllb, be.tr, be.tok = False, FakeTr(), FakeTok()
    before = tg._stats["hit_cap"]
    out = be.translate(["a b c d", "e f g", "h i j k l"], ["x"] * 3)
    assert len(out) == 3 and tg._stats["hit_cap"] - before == 1, (out, tg._stats["hit_cap"] - before)
    assert out.count(tg._CAPPED) == 1 and out[2] != tg._CAPPED, out        # упёршийся в потолок помечен (drop по умолчанию)
    tg.CAP_ACTION = "pass"
    out = be.translate(["a b c d", "e f g", "h i j k l"], ["x"] * 3)
    assert tg._CAPPED not in out, out                                      # pass: отдаём как есть
    tg.CAP_ACTION = "drop"
    assert "no_repeat_ngram_size" not in FakeTr.last_kw and "repetition_penalty" not in FakeTr.last_kw   # по умолчанию не передаём
    tg.NO_REPEAT_NGRAM, tg.REPETITION_PENALTY = 3, 1.1
    be.translate(["a b c d"], ["x"])
    assert FakeTr.last_kw["no_repeat_ngram_size"] == 3 and FakeTr.last_kw["repetition_penalty"] == 1.1
    tg.NO_REPEAT_NGRAM, tg.REPETITION_PENALTY = 0, 1.0
    tg.CAP_LOG_MAX, tg._cap_logged = 2, 0
    be.translate(["a b c d", "e f g"], ["x"] * 2)
    assert tg._cap_logged == 1                                              # образец упёршегося в потолок записан в лог
    tg.CAP_LOG_MAX = 0
    hc, rc = tg._stats["hit_cap"], tg._stats["retry_capped"]
    be.translate(["a b c d", "e f g"], ["x"] * 2, retry=True)
    kw = FakeTr.last_kw
    assert kw["no_repeat_ngram_size"] == 3 and kw["repetition_penalty"] == 1.2 and kw["beam_size"] == 2, kw
    assert tg._stats["hit_cap"] == hc and tg._stats["retry_capped"] - rc == 1          # повторная попытка считается отдельно
    assert kw["max_decoding_length"] == min(tg.MAX_TOKENS, int(2 * 1.6) + 8) or kw["max_decoding_length"] <= 14
    print("✔ hit_cap считает упёршиеся в лимит, GPU_CAP_ACTION=drop помечает их, pass оставляет")


def test_norm_retry():
    n = tg._norm_retry
    assert n("웅~넘 고마워") == "웅 넘 고마워"
    assert n("화이티이이이이이이잉~~~~~") == "화이티이이이잉"        # 6 одинаковых подряд -> 3, тильды убраны
    assert n("ㅋㅋㅋ 굿모닝 ㅎㅎ") == "굿모닝"
    assert n("wow!!!!!!! so....... good") == "wow!!! so... good"
    assert n("Hello world") == "Hello world"
    v1, v2 = tg._retry_view(FakeBackend()), None
    assert isinstance(v1, tg.RetryView)
    be = FakeBackend(); assert tg._retry_view(be) is tg._retry_view(be)
    print("✔ нормализация для повторной попытки (тильды, ㅋㅋ, растянутые буквы)")


def test_zh_aliases():
    old_env, old_models = os.environ.get("OPUS_LANGS"), tg.OPUS_MODELS
    os.environ["OPUS_LANGS"] = "ko,id,ja,zh-tw,zh-cn,pt,es,vi,ru,tl"
    tg.OPUS_MODELS = tg._opus_map()
    m = tg.OPUS_MODELS
    assert "zh-tw" not in m and "zh-cn" not in m and m["zh"] == "Helsinki-NLP/opus-mt-zh-en", m
    assert m["pt"] == tg.ROMANCE and m["ko"] == "Helsinki-NLP/opus-mt-ko-en" and len(m) == 9, m   # zh один раз
    for lg in ("zh", "zt", "zh-cn", "zh-tw"):
        assert tg._candidates(lg)[0] == ("Helsinki-NLP/opus-mt-zh-en", False, ""), (lg, tg._candidates(lg))
    assert tg._candidates("ko")[0][0] == "Helsinki-NLP/opus-mt-ko-en"
    assert tg._candidates("de")[0][0] == tg.OPUS_FALLBACK                      # языки вне списка — как раньше (mul-en)
    os.environ["OPUS_LANGS"] = old_env or "none"
    tg.OPUS_MODELS = old_models
    print("✔ zh-cn/zh-tw/zt сводятся к одной модели opus-mt-zh-en; pt -> ROMANCE; остальные языки — mul-en")


async def main():
    got = []

    async def upipe(request):
        got.append(await request.json())
        return web.Response(text="received")

    up = TestServer(web.Application(client_max_size=10**7))
    up.app.router.add_post("/", upipe)
    await up.start_server()
    tg.UPIPE_URL = f"http://127.0.0.1:{up.port}/"
    tg._queue = asyncio.Queue(maxsize=tg.QUEUE_SIZE)
    tg._session = aiohttp.ClientSession(connector=aiohttp.TCPConnector(limit=tg.SEND_CONCURRENCY))
    be = FakeBackend()
    tg._backends[tg.OPUS_FALLBACK] = be
    tg._ready = True
    asyncio.create_task(tg._worker())

    app = web.Application()
    app.router.add_post("/", tg.handle_translate)
    app.router.add_get("/stats", tg.handle_stats)
    client = TestClient(TestServer(app))
    await client.start_server()
    for i in range(40):
        txt = "SAME text %d" % i if i % 5 == 0 else ("LONG text %d" % i if i % 7 == 0 else ("CAP text %d" % i if i % 11 == 0 else "hola mundo %d" % i))
        r = await client.post("/", json={"detected_lang": "es" if i % 2 else "tl", "content": txt, "external_id": f"t1_{i}"})
        assert r.status == 202, await r.text()
    for _ in range(100):
        await asyncio.sleep(0.1)
        if tg._queue.empty() and not tg._bucket_items and tg._stats["batches"] and len(got) >= 28:
            break
    await asyncio.sleep(0.3)
    st = await (await client.get("/stats")).json()
    s = st["stats"]
    expect_same = len([i for i in range(40) if i % 5 == 0])
    expect_long = len([i for i in range(40) if i % 5 and i % 7 == 0])
    expect_cap = len([i for i in range(40) if i % 5 and i % 7 and i % 11 == 0])
    assert s["identical"] == expect_same and s["too_long"] == expect_long and s["capped_dropped"] == expect_cap, s
    assert s["translated"] == 40 - expect_same - expect_long - expect_cap and s["returned"] == s["translated"] == len(got), (s, len(got))
    bl = st["by_len"]
    assert sum(v["translated"] + v["identical"] + v["capped"] for v in bl.values()) == 40 - expect_long, bl
    assert sum(v["capped"] for v in bl.values()) == expect_cap and sum(v["identical"] for v in bl.values()) == expect_same, bl
    assert all(g["pretranslated"].startswith("EN: ") for g in got) and all("translate_route" not in g for g in got)
    assert sum(st["identical_by_lang"].values()) == expect_same, st["identical_by_lang"]
    assert st["wait_ema_s"] >= 0 and st["wait_max_recent_s"] >= 0 and s["batches"] >= 4
    assert st["avg_batch"] <= tg.BATCH_SIZE and st["dt_ema_s"] > 0 and st["hit_cap_pct"] >= 0
    # второй шанс: RECOVER возвращается переводом, CAP со второй попытки тоже зацикливается и отбрасывается
    n2 = len(got); rs0 = {k: tg._stats[k] for k in ("capped_retried", "retry_ok", "retry_failed", "capped_dropped", "translated")}
    for k, txt in enumerate(["RECOVER ~~~ ㅋㅋ text", "CAP again text"]):
        r = await client.post("/", json={"detected_lang": "ko", "content": txt, "external_id": f"t1_r{k}"})
        assert r.status == 202
    for _ in range(80):
        await asyncio.sleep(0.1)
        if len(got) >= n2 + 1 and tg._stats["retry_failed"] - rs0["retry_failed"] >= 1:
            break
    await asyncio.sleep(0.3)
    d = {k: tg._stats[k] - rs0[k] for k in rs0}
    assert d == {"capped_retried": 2, "retry_ok": 1, "retry_failed": 1, "capped_dropped": 1, "translated": 1}, d
    assert [g["pretranslated"] for g in got[n2:]] == ["EN: RECOVER text"], got[n2:]      # вернули нормализованный перевод
    assert any(retry and "RECOVER text" in texts for texts, retry in be.calls), be.calls
    print("✔ второй шанс: нормализованный текст переведён заново (retry_ok), безнадёжный отброшен (retry_failed)")
    # очистка эмодзи, перевод пустого после очистки не запрашивается, одинаковые тексты переводятся один раз
    s0 = dict(tg._stats); n0 = len(got); calls = []
    orig = be.translate
    be.translate = lambda texts, srcs: (calls.append(list(texts)), orig(texts, srcs))[1]
    extra = ["dup mensaje igual"] * 3 + ["😭😭😭 🙏", "hola 😊 amigo ♪"]
    for k, txt in enumerate(extra):
        r = await client.post("/", json={"detected_lang": "id", "content": txt, "external_id": f"t1_x{k}"})
        assert r.status == 202
    for _ in range(60):
        await asyncio.sleep(0.1)
        if len(got) >= n0 + 4:
            break
    await asyncio.sleep(0.2)
    s1 = tg._stats
    assert s1["dup_saved"] - s0["dup_saved"] == 2, (s1["dup_saved"], s0["dup_saved"])
    assert s1["empty_after_clean"] - s0["empty_after_clean"] == 1
    assert s1["emoji_stripped"] - s0["emoji_stripped"] == 2
    new = got[n0:]
    assert sorted(g["pretranslated"] for g in new) == sorted(["EN: dup mensaje igual"] * 3 + ["EN: hola amigo"]), new
    sent_texts = [t for c in calls for t in c]
    assert sent_texts.count("dup mensaje igual") == 1 and all("😊" not in t and "😭" not in t for t in sent_texts), sent_texts
    be.translate = orig
    # GPU_IDENTICAL_ACTION=english: латиница с гласной возвращается как английский, остальное отбрасывается
    n1 = len(got); r0 = tg._stats["identical_rescued_en"]
    tg.IDENTICAL_ACTION = "english"
    for k, txt in enumerate(["SAME english phrase 😍", "SAME 한국어 문장", "SAME XQZ", "SAME sweet"]):
        r = await client.post("/", json={"detected_lang": "so", "content": txt, "external_id": f"t1_e{k}", "links_suffix": " -- https://a.com"})
        assert r.status == 202
    for _ in range(60):
        await asyncio.sleep(0.1)
        if len(got) >= n1 + 2:
            break
    await asyncio.sleep(0.3)
    tg.IDENTICAL_ACTION = "drop"
    assert len(got) == n1 + 2 and tg._stats["identical_rescued_en"] - r0 == 2, (len(got) - n1, tg._stats["identical_rescued_en"] - r0)
    rescued = got[n1:]
    assert all(g["detected_lang"] == "en" and g["pretranslated"] == g["content"] for g in rescued), rescued
    assert sorted(g["content"] for g in rescued) == ["SAME english phrase 😍", "SAME sweet"], rescued
    assert tg._rescuable_english("Kindly dm me") and not tg._rescuable_english("SM-SITJF2") and not tg._rescuable_english("네 선생님")
    print("✔ GPU_IDENTICAL_ACTION=english возвращает латиницу как английский, коды и не-латиницу отбрасывает")
    print(f"✔ эмодзи убираются, пустое после очистки не переводится, дубликаты переводятся один раз")
    print(f"✔ батчинг/возврат/идентичные по языкам: {st['identical_by_lang']} | wait_ema={st['wait_ema_s']}s | avg_batch={st['avg_batch']}")
    await client.close(); await up.close(); await tg._session.close()


test_backend_hit_cap()
test_zh_aliases()
test_norm_retry()
asyncio.run(main())
print("ВСЕ ТЕСТЫ ПРОЙДЕНЫ")
