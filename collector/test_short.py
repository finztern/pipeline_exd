"""Самопроверка SHORT_FOREIGN_CHARS: python3 test_short.py"""
import asyncio, os, sys
from datetime import datetime, timedelta, timezone
os.environ.update({"LANG_FILTER": "en", "URL_DEDUP_MODE": "off", "TRANSLATE": "true", "MIN_TEXT_LEN": "7", "NSFW_FILTER": "false"})
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import aiohttp   # noqa: E402
import collector as c   # noqa: E402


def mk(i, text):
    now = datetime.now(timezone.utc) - timedelta(minutes=1)
    return {"content": text, "created_at": now.strftime("%Y-%m-%dT%H:%M:%SZ"), "domain": "reddit.com",
            "url": f"https://www.reddit.com/r/x/comments/p{i}/t/c{i}/", "external_id": f"t1_s{i}", "author": "bob"}


async def main():
    c._session = aiohttp.ClientSession()
    gpu = []
    c._forward_gpu = lambda item, raw: gpu.append(item)
    async def fwd(item): return True
    c.forward_to_upipe = fwd
    c.GPU_BACKEND = True
    c._tr_state.update({"ok": True, "fill": 0.0, "installed": frozenset({"de", "en"})})
    c._detect_lang = lambda content: ("de", 0.97)          # детектор «видит» немецкий везде
    short, long_ = "Kindly dm me", "Das ist wirklich ein sehr schöner Blickwinkel, danke für das Teilen"
    c.SHORT_FOREIGN_CHARS = 0                                # выключено: поведение прежнее
    assert await c._process_item(mk(1, short)) == "to_gpu" and len(gpu) == 1
    c.SHORT_FOREIGN_CHARS = 25                               # включено: короткое не идёт на GPU, длинное идёт
    assert await c._process_item(mk(2, short)) == "filtered_lang" and len(gpu) == 1
    assert await c._process_item(mk(3, long_)) == "to_gpu" and len(gpu) == 2
    assert c._stats["filtered_short_foreign"] == 1
    c._detect_lang = lambda content: ("en", 0.99)            # английский короткий текст порог не затрагивает
    assert await c._process_item(mk(4, short)) == "OK"
    await c._session.close()
    print("✔ SHORT_FOREIGN_CHARS: короткие «иностранные» не уходят на GPU, длинные и английские — как раньше")

asyncio.run(main())
