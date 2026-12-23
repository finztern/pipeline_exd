import asyncio
import logging
import math
import os
import random
import re
import sys
import time
import zlib
from collections import Counter, deque
from datetime import datetime
from typing import NamedTuple, Optional

import orjson
from aiohttp import web, ClientTimeout

from route_manager import RouteManager, multipart_file, is_mangled
from spool import Spool

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [transactioneer] %(levelname)s %(message)s",
    handlers=[logging.StreamHandler(sys.stdout)],
)
log = logging.getLogger(__name__)

TRANSACTIONEER_PORT = int(os.getenv("TRANSACTIONEER_PORT", "8002"))
UPLOAD_API_URL      = os.getenv("UPLOAD_API_URL", "http://upload.exorde.network/v1/upload")
MAIN_ADDRESS        = os.getenv("MAIN_ADDRESS", "")
UPLOAD_API_TIMEOUT  = int(os.getenv("UPLOAD_API_TIMEOUT", "120"))
MAX_RETRIES         = max(1, int(os.getenv("UPLOAD_MAX_RETRIES", "3")))
UPLOAD_CONCURRENCY  = max(1, int(os.getenv("UPLOAD_CONCURRENCY", "6")))
# Гайд Exorde: в одной загрузке 1..100 элементов («Too many items» -> 400). Больший вход режем на части.
UPLOAD_MAX_ITEMS    = max(1, int(os.getenv("UPLOAD_MAX_ITEMS", "100")))
# Как делить входящий батч (от bpipe приходит любое число элементов) на загрузки:
#   domain (по умолчанию) — по одной загрузке на каждый домен (reddit.com, threads.net, ...); все загрузки батча стартуют
#                           одновременно и сразу: без таймаутов и без накопления между батчами
#   none                  — одна загрузка на весь батч (как раньше); только больше UPLOAD_MAX_ITEMS режется на части
UPLOAD_SPLIT        = os.getenv("UPLOAD_SPLIT", "domain").strip().lower()
if UPLOAD_SPLIT not in ("domain", "none"):
    UPLOAD_SPLIT = "domain"
# Разбивка по доменам даёт несколько загрузок на один батч, поэтому лимит одновременных загрузок увеличивается во столько
# раз, чтобы они не ждали друг друга в очереди семафора (объём данных тот же, соединений aiohttp по умолчанию до 100)
UPLOAD_SPLIT_CONC_MULT = max(1, int(os.getenv("UPLOAD_SPLIT_CONC_MULT", "3")))
# Локальная валидация перед отправкой: невалидный элемент не должен ронять весь батч.
VALIDATE            = os.getenv("VALIDATE", "true").lower() in ("1", "true", "yes", "on")
# Окно свежести created_at; 0 = не проверять (бэкфилл, когда его явно запросил Exorde Labs).
VALIDATE_MAX_AGE    = max(0, int(os.getenv("VALIDATE_MAX_AGE_SECONDS", "86400")))
VALIDATE_MAX_FUTURE = max(0, int(os.getenv("VALIDATE_MAX_FUTURE_SECONDS", "300")))
DEBUG_DUMP_MAX      = max(0, int(os.getenv("UPLOAD_DEBUG_DUMP_MAX", "20")))
# warn (по умолчанию): нарушения платформенных правил только считаются и логируются; drop: такие элементы отбрасываются
VALIDATE_PLATFORM   = os.getenv("VALIDATE_PLATFORM", "warn").strip().lower()
# Предохранитель: если валидация выбросила >= RATIO элементов за окно из WINDOW штук, это почти наверняка ошибка
# правил или парсера, а не «весь поток плохой» — на BYPASS секунд пропускаем элементы как раньше и громко сообщаем.
VALIDATE_FAILSAFE   = os.getenv("VALIDATE_FAILSAFE", "true").lower() in ("1", "true", "yes", "on")
FAILSAFE_WINDOW     = max(20, int(os.getenv("VALIDATE_FAILSAFE_WINDOW", "200")))
FAILSAFE_RATIO      = float(os.getenv("VALIDATE_FAILSAFE_RATIO", "0.9"))
FAILSAFE_BYPASS_S   = max(10, int(os.getenv("VALIDATE_FAILSAFE_BYPASS_SECONDS", "120")))

# Очередь в памяти: всё, что не помещается, уходит на диск (а не растёт в RAM без предела)
QUEUE_MAX_ITEMS     = max(UPLOAD_MAX_ITEMS, int(os.getenv("QUEUE_MAX_ITEMS", "5000")))
UPLOAD_MAX_BYTES    = int(os.getenv("UPLOAD_MAX_BYTES", str(45 * 1024 * 1024)))   # лимит сервера 50 МБ
# Дисковый буфер неотправленного; SPOOL_MAX_MB=0 — выключен
SPOOL_DIR           = os.getenv("SPOOL_DIR", "/data/spool")
SPOOL_MAX_MB        = max(0, int(os.getenv("SPOOL_MAX_MB", "200")))
SPOOL_RETRY_S       = max(1.0, float(os.getenv("SPOOL_RETRY_SECONDS", "15")))
DRAIN_SECONDS       = max(0.0, float(os.getenv("DRAIN_SECONDS", "10")))
# Память об уже принятых (domain, external_id): повтор между батчами не оплачивается; 0 — выключено
RECENT_DEDUP_MAX    = max(0, int(os.getenv("RECENT_DEDUP_MAX", "200000")))
# Сколько дополнительных запросов можно потратить, чтобы найти элемент, из-за которого сервер отверг всю загрузку
# Диагностика: сколько загрузок с отклонёнными элементами разобрать, чтобы найти, какие именно элементы отклоняет сервер.
# Повторная отправка принятого безопасна (считается дубликатом), но запросов выходит много; 0 — выключено
REJECT_PROBE_MAX    = max(0, int(os.getenv("REJECT_PROBE_MAX", "0")))
# Дамп отправляемых элементов в SPOOL_DIR/sample.log (без эмбеддингов): сколько штук и по какому фильтру
SAMPLE_MAX          = max(0, int(os.getenv("SAMPLE_MAX", "0")))
SAMPLE_LANG         = os.getenv("SAMPLE_LANG", "").strip().lower()
SAMPLE_DOMAIN       = os.getenv("SAMPLE_DOMAIN", "").strip().lower()
# Сравнение: первые N элементов указанного домена отправляются по одному, ответ сервера (принят / дубль / отклонён)
# записывается в SPOOL_DIR/classified.log. Узнать это можно только при первой отправке, потом всё станет дублями
CLASSIFY_MAX        = max(0, int(os.getenv("CLASSIFY_MAX", "0")))
CLASSIFY_DOMAIN     = os.getenv("CLASSIFY_DOMAIN", "").strip().lower()
SCHEMA_BISECT_MAX   = max(0, int(os.getenv("SCHEMA_BISECT_MAX", "30")))

ROUTE_FAIL_STATUS = {403, 407, 451, 500, 502, 503, 504}
_ADDR_RE = re.compile(r"^0x[0-9a-fA-F]{40}$")
routes = RouteManager(UPLOAD_API_URL)
UPLOAD_CONCURRENCY_EFFECTIVE = UPLOAD_CONCURRENCY * (UPLOAD_SPLIT_CONC_MULT if UPLOAD_SPLIT == "domain" else 1)
spool = Spool(SPOOL_DIR, SPOOL_MAX_MB * 1024 * 1024)

_started = time.monotonic()
_stats = {
    "batches_received": 0,
    "items_received": 0,
    "items_dropped_validation": 0,
    "items_validation_bypassed": 0,
    "uploads_success": 0,
    "uploads_failed": 0,
    "items_accepted": 0,
    "items_dup_recent": 0,
    "items_spooled": 0,
    "items_replayed": 0,
    "items_expired": 0,
    "items_rejected_schema": 0,
    "items_lost": 0,
}
_totals = {"accepted": 0, "rejected": 0, "duplicates": 0}
_events: deque = deque()
_recent: dict = {}          # hash((domain, external_id)) -> None, порядок вставки = возраст
_vdrop: Counter = Counter()
_vwarn: Counter = Counter()
_win_n = 0
_win_drop = 0
_bypass_until = 0.0
_vlogged: Counter = Counter()
_dbg_written = 0
# Причина полной остановки выгрузки (заблокированный/некорректный MAIN_ADDRESS); пусто = работаем.
_stop_reason = ""

RATE_WINDOWS = (("10m", 600), ("30m", 1800), ("60m", 3600))
_dom_buckets: deque = deque()
_dom_totals = {"s": Counter(), "x": Counter()}
_DOM_MAX = 1000
_dom_out: dict = {}            # домен -> [отправлено, принято, отклонено, дубликаты] по ответам сервера

# Сквозная трассировка задержки (выключена по умолчанию): TRACE_SAMPLE=N — пишем в лог "TRACE <этап> <external_id> <epoch>"
# для 1 из N элементов. Элемент выбирается по crc32(external_id), поэтому во всех сервисах трассируются одни и те же.
# Сводка: ./run.sh logs --no-color --since 10m ... | python3 tools/trace_latency.py
TRACE_SAMPLE = int(os.getenv("TRACE_SAMPLE", "0") or 0)


def _trace(stage: str, eid) -> None:
    if TRACE_SAMPLE and eid and zlib.crc32(str(eid).encode()) % TRACE_SAMPLE == 0:
        log.info(f"TRACE {stage} {eid} {time.time():.3f}")


def _trace_items(stage: str, items) -> None:
    if TRACE_SAMPLE:
        for it in items:
            try:
                _trace(stage, it.eid if isinstance(it, Item) else it["item"].get("external_id"))
            except Exception:
                pass


# ───────────────────────── валидация (без jsonschema: ~8 мкс на элемент) ─────────────────────────

_LABELS = frozenset((
    "Business", "People", "Investing", "Health", "Law", "Economy", "Technology", "Sports",
    "Cryptocurrency", "Environment", "Politics", "Finance", "Science", "Entertainment", "Social",
))
_EMOTIONS = frozenset((
    "love", "admiration", "joy", "approval", "caring", "excitement", "gratitude", "desire", "anger",
    "optimism", "disapproval", "grief", "annoyance", "pride", "curiosity", "neutral", "disgust",
    "disappointment", "realization", "fear", "relief", "confusion", "remorse", "embarrassment",
    "surprise", "sadness", "nervousness",
))
_SOURCE_TYPES = frozenset(("social", "news"))
_REDDIT_ID = re.compile(r"^t[13]_[0-9a-z]+$")
_X_DOMAINS = frozenset(("x.com", "twitter.com"))
_HEX40 = re.compile(r"^[0-9a-f]{40}$")
_EMB_DIM = 384
_NUM = (int, float)


def _num(x) -> bool:
    # bool — подкласс int; NaN отсекается сравнением x == x
    return isinstance(x, _NUM) and not isinstance(x, bool) and x == x


def _check(it, now_ts: float) -> Optional[str]:
    """Возвращает причину отбраковки или None. Мелкие необязательные поля с мусором чинит на месте."""
    if type(it) is not dict:
        return "bad_shape"
    item = it.get("item")
    an = it.get("analysis")
    if type(item) is not dict or type(an) is not dict:
        return "bad_shape"
    if type(it.get("collected_at")) is not str:
        return "collected_at"

    ca = item.get("created_at")
    if type(ca) is not str:
        return "created_at"
    try:
        dt = datetime.fromisoformat(ca)
    except ValueError:
        return "created_at"
    if dt.tzinfo is None:
        return "created_at_tz"
    age = now_ts - dt.timestamp()
    if age < -VALIDATE_MAX_FUTURE:
        return "created_at_future"
    if VALIDATE_MAX_AGE and age > VALIDATE_MAX_AGE:
        return "created_at_old"

    dom, url = item.get("domain"), item.get("url")
    if type(dom) is not str or not dom:
        return "domain"
    if type(url) is not str or not url.startswith(("http://", "https://")):
        return "url"
    lang = item.get("language")
    if type(lang) is not str or not 1 <= len(lang) <= 3:
        return "language"
    rc = item.get("raw_content")
    if type(rc) is not str or not rc.strip():
        return "raw_content"
    tc = item.get("translated_content")
    if type(tc) is not str or not tc.strip():
        return "translated_content"
    eid = item.get("external_id")
    if type(eid) is not str or not eid:
        return "external_id"

    s = item.get("summary")
    if s is not None:
        if s == "":
            del item["summary"]
        elif type(s) is not str:
            return "summary_type"        # объект вместо строки = отклонение всего батча на сервере
        else:
            try:
                if type(orjson.loads(s)) is not dict:
                    return "summary_json"
            except orjson.JSONDecodeError:
                return "summary_json"

    # необязательные поля: пустое/некорректное убираем, а не отклоняем элемент
    a = item.get("author", "")
    if a is not None and (a == "" or type(a) is not str or not _HEX40.match(a)):
        item.pop("author", None)
    p = item.get("picture")
    if "picture" in item and (type(p) is not str or not p.startswith(("http://", "https://"))):
        del item["picture"]
    if item.get("external_parent_id") == "":
        item["external_parent_id"] = None
    if "external_parent_id" not in item and dom.lower() not in _X_DOMAINS:
        item["external_parent_id"] = None        # как в примерах гайда: у верхнеуровневых элементов явный null
    item.pop("platform", None)           # проставляется на сервере, слать нельзя

    cl = an.get("classification")
    if type(cl) is not dict or cl.get("label") not in _LABELS:
        return "label"
    sc = cl.get("score")
    if not _num(sc) or not 0 <= sc <= 1:
        return "label_score"
    se = an.get("sentiment")
    if not _num(se) or not -1 <= se <= 1:
        return "sentiment"
    emb = an.get("embedding")
    if type(emb) is not list or len(emb) != _EMB_DIM:
        return "embedding_dim"
    try:
        if min(emb) == max(emb):         # нули / константа — сервер отклоняет
            return "embedding_const"
        if not math.isfinite(sum(emb)):
            return "embedding_nan"
    except TypeError:                    # null (NaN после сериализации) или нечисло в векторе
        return "embedding_type"
    if an.get("source_type") not in _SOURCE_TYPES:
        return "source_type"
    em = an.get("emotion")
    if type(em) is not dict or not em.keys() >= _EMOTIONS:
        return "emotion"
    for v in em.values():
        if not _num(v) or not 0 <= v <= 1:
            return "emotion_value"
    kw = an.get("top_keywords")
    if type(kw) is not list:
        return "keywords"
    for k in kw:
        if type(k) is not str:
            return "keywords"
    ls = an.get("language_score")
    if ls is not None and (not _num(ls) or not 0 <= ls <= 1):
        return "language_score"
    return None


def _platform_check(item: dict) -> Optional[str]:
    """Правила гайда, раздел 3 (host url == domain, формат id и родителя Reddit). Сервер на них, судя по практике,
    не отклоняет, а нестандартные парсеры (threads.com vs threads.net, mastodon-инстансы, twitter.com vs x.com) их
    нарушают, поэтому по умолчанию это предупреждения (VALIDATE_PLATFORM=warn), а не причина выбросить элемент."""
    url, dom, eid = item["url"], item["domain"], item["external_id"]
    host = url.split("://", 1)[1].split("/", 1)[0].split(":", 1)[0].lower()
    d = dom.lower()
    if host != d and not host.endswith("." + d):
        return "url_domain"
    if d == "reddit.com":
        if not _REDDIT_ID.match(eid) or eid[3:] not in url:
            return "reddit_external_id"
        par = item.get("external_parent_id")
        if eid.startswith("t3_"):
            if par:
                return "reddit_post_parent"
        elif not par or not _REDDIT_ID.match(par):
            return "reddit_comment_parent"
    return None


def validate_batch(items: list) -> list:
    global _win_n, _win_drop, _bypass_until
    if not VALIDATE:
        return items
    if VALIDATE_FAILSAFE and time.monotonic() < _bypass_until:
        _stats["items_validation_bypassed"] += len(items)
        return items
    now_ts = time.time()
    ok: list = []
    seen_url: set = set()
    seen_id: set = set()
    for it in items:
        r = _check(it, now_ts)
        if r is None:
            w = _platform_check(it["item"])
            if w:
                if VALIDATE_PLATFORM == "drop":
                    r = w
                else:
                    _vwarn[w] += 1
                    if _vlogged["w_" + w] < 3:
                        _vlogged["w_" + w] += 1
                        log.warning(f"⚠️ нарушение правила платформы ({w}, элемент отправляется): {str(it['item']['url'])[:120]}")
        if r is None:
            item = it["item"]
            key = (item["domain"], item["external_id"])
            if item["url"] in seen_url or key in seen_id:
                r = "dup_in_batch"       # дубль внутри батча не оплачивается
            else:
                seen_url.add(item["url"])
                seen_id.add(key)
        if r is None:
            ok.append(it)
            continue
        _vdrop[r] += 1
        if _vlogged[r] < 3:
            _vlogged[r] += 1
            try:
                u = it["item"]["url"]
            except Exception:
                u = "?"
            log.warning(f"🧹 элемент отброшен ({r}): {str(u)[:120]}")
    if VALIDATE_FAILSAFE:
        _win_n += len(items)
        _win_drop += len(items) - len(ok)
        if _win_n >= FAILSAFE_WINDOW:
            if _win_drop / _win_n >= FAILSAFE_RATIO:
                _bypass_until = time.monotonic() + FAILSAFE_BYPASS_S
                log.critical(
                    f"🚨 валидация отбросила {_win_drop} из {_win_n} последних элементов — это похоже на ошибку правил или "
                    f"парсера. Предохранитель: {FAILSAFE_BYPASS_S}с элементы идут без валидации. Причины: {dict(_vdrop.most_common(5))}")
            _win_n = _win_drop = 0
    return ok


# ───────────────────────── статистика ─────────────────────────

def _dom_record(items: list, kind: str):
    minute = int(time.time() // 60)
    if not _dom_buckets or _dom_buckets[-1][0] != minute:
        _dom_buckets.append((minute, {"s": Counter(), "x": Counter()}))
        while _dom_buckets and _dom_buckets[0][0] <= minute - 60:
            _dom_buckets.popleft()
    for it in items:
        domain = it.domain[:100]
        if domain not in _dom_totals[kind] and len(_dom_totals[kind]) >= _DOM_MAX:
            domain = "other"
        _dom_buckets[-1][1][kind][domain] += 1
        _dom_totals[kind][domain] += 1


def _dom_outcome(items: list, accepted: int, rejected: int, dups: int):
    """При UPLOAD_SPLIT=domain в загрузке один домен, и счётчики сервера точно относятся к нему."""
    domains = {i.domain for i in items}
    d = next(iter(domains)) if len(domains) == 1 else "mixed"
    if d not in _dom_out and len(_dom_out) >= _DOM_MAX:
        d = "other"
    row = _dom_out.setdefault(d, [0, 0, 0, 0])
    for k, v in enumerate((len(items), accepted, rejected, dups)):
        row[k] += v


def _dom_snapshot() -> dict:
    now_min = int(time.time() // 60)
    up = max(60.0, time.monotonic() - _started)
    wins = {}
    for name, m in (("10m", 10), ("30m", 30), ("60m", 60)):
        s, x = Counter(), Counter()
        for mi, d in _dom_buckets:
            if mi > now_min - m:
                s.update(d["s"])
                x.update(d["x"])
        wins[name] = {"s": dict(s), "x": dict(x), "window_s": int(min(m * 60, up))}
    return {"totals": {"s": dict(_dom_totals["s"]), "x": dict(_dom_totals["x"])}, "windows": wins}


def _record(accepted: int, rejected: int, duplicates: int):
    now = time.monotonic()
    _totals["accepted"] += accepted
    _totals["rejected"] += rejected
    _totals["duplicates"] += duplicates
    _events.append((now, accepted, rejected, duplicates))
    cut = now - RATE_WINDOWS[-1][1]
    while _events and _events[0][0] < cut:
        _events.popleft()


def _rates() -> dict:
    now = time.monotonic()
    uptime = now - _started
    out = {}
    for name, window in RATE_WINDOWS:
        win = max(1.0, min(float(window), uptime))
        cut = now - window
        a = r = d = 0
        for ts, x, y, z in _events:
            if ts >= cut:
                a += x
                r += y
                d += z
        out[name] = {
            "accepted_per_sec": round(a / win, 3),
            "rejected_per_sec": round(r / win, 3),
            "duplicates_per_sec": round(d / win, 3),
            "window_s": int(win),
        }
    return out


def _validation_snapshot() -> dict:
    return {
        "enabled": VALIDATE,
        "max_age_s": VALIDATE_MAX_AGE,
        "dropped": _stats["items_dropped_validation"],
        "bypassed": _stats["items_validation_bypassed"],
        "bypass_active": time.monotonic() < _bypass_until,
        "platform_mode": VALIDATE_PLATFORM,
        "reasons": dict(_vdrop),
        "platform_warnings": dict(_vwarn),
    }


# ───────────────────────── выгрузка ─────────────────────────

_SPLIT = object()    # 413: батч надо разделить
_SCHEMA = object()   # 400 schema: в батче есть плохой элемент
_RETRY = object()    # временный сбой: данные целы, отправить позже
# None — окончательный отказ, повтор не поможет


class Item(NamedTuple):
    data: bytes        # элемент сериализуется один раз; загрузка потом только склеивает байты
    domain: str
    key: int           # 0 — не участвует в дедупе
    created: float     # epoch; 0 — неизвестно
    eid: str


def make_item(it) -> Item:
    data = orjson.dumps(it, default=str)
    domain, eid, created = "unknown", "", 0.0
    try:
        item = it["item"]
        d = item.get("domain")
        if isinstance(d, str) and d.strip():
            domain = d.strip().lower()
        e = item.get("external_id")
        if isinstance(e, str):
            eid = e
        created = datetime.fromisoformat(item["created_at"]).timestamp()
    except Exception:
        pass            # сюда попадают только элементы, пропущенные без валидации
    return Item(data, domain, hash((domain, eid)) if eid else 0, created, eid)


class SendQueue:
    """Очередь по доменам. Свободный воркер забирает всё накопленное по домену (до лимита): пока воркеры свободны,
    элементы уходят сразу, без таймеров; под нагрузкой загрузки сами становятся крупнее."""

    def __init__(self):
        self.groups: dict = {}
        self.size = 0
        self.wake = asyncio.Event()

    def put(self, items: list):
        for it in items:
            key = it.domain if UPLOAD_SPLIT == "domain" else ""
            q = self.groups.get(key)
            if q is None:
                q = self.groups[key] = deque()
            q.append(it)
        self.size += len(items)
        if self.size:
            self.wake.set()

    def take(self) -> list:
        if not self.size:
            return []
        key = next(iter(self.groups))
        q = self.groups.pop(key)
        chunk, nbytes = [], 0
        while q and len(chunk) < UPLOAD_MAX_ITEMS:
            nbytes += len(q[0].data) + 1
            if chunk and nbytes > UPLOAD_MAX_BYTES:
                break
            chunk.append(q.popleft())
        if q:
            self.groups[key] = q            # остаток — в конец, чтобы большой домен не задерживал остальные
        self.size -= len(chunk)
        return chunk


_queue = SendQueue()
_inflight: dict = {}
_bg_tasks: list = []
_probe_left = REJECT_PROBE_MAX
_sample_left = SAMPLE_MAX
_classify_left = CLASSIFY_MAX if CLASSIFY_DOMAIN else 0
_probe_tasks: set = set()
_probe_sem = asyncio.Semaphore(1)


def _remember(key: int) -> bool:
    """False — такой элемент уже был."""
    if not key or not RECENT_DEDUP_MAX:
        return True
    if key in _recent:
        return False
    _recent[key] = None
    if len(_recent) > RECENT_DEDUP_MAX:
        del _recent[next(iter(_recent))]
    return True


async def _to_spool(items: list) -> bool:
    ok = await asyncio.to_thread(spool.save, [i.data for i in items], time.time_ns())
    if ok:
        _stats["items_spooled"] += len(items)
    return ok


def _lose(items: list):
    """Окончательно потерянные элементы: учитываем и разрешаем прислать их заново."""
    _stats["items_lost"] += len(items)
    for i in items:
        _recent.pop(i.key, None)
    _dom_record(items, "x")
    _trace_items("t_fail", items)


def _backoff(attempt: int) -> float:
    """Экспоненциальная задержка с jitter: ~1-2с, ~2-4с, ~4-8с..."""
    return min(30.0, 2.0 ** (attempt - 1)) * random.uniform(1.0, 2.0)


def _dump_debug(file_id, items: list):
    global _dbg_written
    if _dbg_written >= DEBUG_DUMP_MAX:
        return
    _dbg_written += 1
    try:
        with open(f"/tmp/rejected_batch_{file_id}.json", "wb") as f:
            sample = [orjson.loads(i.data) for i in items[:3]]
            f.write(orjson.dumps({"items": sample, "kind": "SPOTTING"}, option=orjson.OPT_INDENT_2))
    except Exception as de:
        log.warning(f"Не удалось сохранить debug файл: {de}")


async def upload_to_api(items: list, main_address: str):
    """dict ответа API | _SPLIT | _SCHEMA | _RETRY | None. Повторы по гайду: только 5xx / 429 / сетевые ошибки."""
    global _stop_reason
    body = b'{"items":[' + b",".join(i.data for i in items) + b'],"kind":"SPOTTING"}'
    # с одним маршрутом быстрый повтор бесполезен (VPN переключается секундами) — ждём по экспоненте
    alone = len(getattr(routes, "routes", ())) <= 1

    delay = 0.0
    for attempt in range(1, MAX_RETRIES + 1):
        if _stop_reason:
            return None
        if delay:
            log.info(f"🔄 Повторная попытка {attempt}/{MAX_RETRIES} через {delay:.1f}с...")
            await asyncio.sleep(delay)
        delay = 0.0

        route = routes.pick()
        if route is None:
            log.error("❌ нет доступных маршрутов выгрузки")
            delay = _backoff(attempt)
            continue

        status, text, retry_after = 0, "", None
        t0 = time.monotonic()
        try:
            payload, ctype = multipart_file(f"batch_{int(time.time())}.json", body)
            async with route.request(
                "POST",
                UPLOAD_API_URL,
                data=payload,
                headers={"MAIN_ADDRESS": main_address, "Content-Type": ctype},
                timeout=ClientTimeout(total=UPLOAD_API_TIMEOUT),
            ) as resp:
                status = resp.status
                raw = await resp.read()
                if status == 200:
                    data = orjson.loads(raw)
                    routes.report_success(route)
                    rejected = data.get("rejected_items", 0)
                    log.info(
                        f"✅ Загружено | file_id={data.get('file_id', '?')} | "
                        f"отправлено={len(items)} принято={data.get('filtered_items', 0)} "
                        f"отклонено={rejected} дубликаты={data.get('duplicate_items', 0)} | "
                        f"API обработка={data.get('processing_time_ms', 0)}ms | "
                        f"{route.name} {(time.monotonic() - t0) * 1000:.0f}ms"
                    )
                    if rejected > 0:
                        log.warning(f"⚠️ Полный ответ API: {orjson.dumps(data).decode()[:2000]}")
                        _dump_debug(data.get("file_id", "?"), items)
                    return data
                text = raw.decode("utf-8", "replace")
                retry_after = resp.headers.get("Retry-After")
        except asyncio.TimeoutError:
            log.error(f"⏱️ Таймаут via {route.name} (попытка {attempt}/{MAX_RETRIES})")
            routes.report_failure(route)
            delay = _backoff(attempt) if alone else random.uniform(0.1, 0.4)
            continue
        except Exception as e:
            log.error(f"❌ Ошибка загрузки via {route.name} (попытка {attempt}/{MAX_RETRIES}): {type(e).__name__}: {e}")
            routes.report_failure(route)
            delay = _backoff(attempt) if alone else random.uniform(0.1, 0.4)
            continue

        log.error(f"❌ HTTP {status} via {route.name}: {text[:300]}")
        low = text.lower()

        if status == 403 and "main_address" in low and ("block" in low or "ban" in low):
            _stop_reason = "main_address is blocked (HTTP 403): выгрузка остановлена"
            log.critical(f"⛔ {_stop_reason}")
            return None
        if status == 400 and is_mangled(status, text):
            routes.report_failure(route)            # прокси испортил multipart — это маршрут, а не данные
            delay = random.uniform(0.1, 0.4)
            continue
        if status in (400, 422):
            if "schema" in low:
                _dump_debug(f"schema_{int(time.time())}", items)
                return _SCHEMA
            return None                              # повтор бессмысленен
        if status == 413:
            return _SPLIT if len(items) > 1 else None
        if status == 429:
            try:
                delay = min(60.0, float(retry_after)) if retry_after else _backoff(attempt)
            except ValueError:
                delay = _backoff(attempt)
            continue
        if status in ROUTE_FAIL_STATUS:
            routes.report_failure(route)
        if status >= 500:
            delay = _backoff(attempt)
            continue
        if status in (403, 407, 451):                # ошибка маршрута, не сервера
            delay = random.uniform(0.1, 0.4)
            continue
        return None                                  # прочие 4xx: повтор не поможет

    log.error(f"❌ Все {MAX_RETRIES} попытки загрузки исчерпаны")
    return _RETRY


async def _send_chunk(items: list, budget: Optional[list] = None, replay: bool = False, outcome: Optional[list] = None) -> bool:
    """True — с чанком закончено (отправлен или отброшен окончательно); False — надо повторить позже."""
    budget = [SCHEMA_BISECT_MAX] if budget is None else budget
    result = await upload_to_api(items, MAIN_ADDRESS)
    split = result is _SPLIT
    if result is _SCHEMA and len(items) > 1 and budget[0] >= 2:
        budget[0] -= 2
        split = True
    if split:
        half = len(items) // 2
        log.warning(f"✂️ делю батч {len(items)} -> {half}+{len(items) - half}")
        done = await asyncio.gather(_send_chunk(items[:half], budget, replay), _send_chunk(items[half:], budget, replay))
        return all(done)
    if isinstance(result, dict):
        accepted = result.get("filtered_items", 0)
        _stats["uploads_success"] += 1
        _stats["items_accepted"] += accepted
        if replay:
            _stats["items_replayed"] += len(items)
        _record(accepted, result.get("rejected_items", 0), result.get("duplicate_items", 0))
        _dom_outcome(items, accepted, result.get("rejected_items", 0), result.get("duplicate_items", 0))
        if outcome is not None:
            outcome.append(result)
        global _probe_left
        if result.get("rejected_items", 0) and _probe_left > 0 and not replay:
            _probe_left -= 1
            t = asyncio.create_task(_probe(items))
            _probe_tasks.add(t)
            t.add_done_callback(_probe_tasks.discard)
        _dom_record(items, "s")
        _trace_items("t_done", items)
        return True
    _stats["uploads_failed"] += 1
    if result is _RETRY:
        if replay:
            return False                    # файл остаётся в спуле
        if await _to_spool(items):
            return True
    if result is _SCHEMA:
        _stats["items_rejected_schema"] += len(items)
    _lose(items)
    return True


async def _find_rejected(items: list) -> list:
    """Делением пополам ищет элементы, которые сервер считает отклонёнными (его ответ — только счётчик)."""
    res = await upload_to_api(items, MAIN_ADDRESS)
    if not isinstance(res, dict) or not res.get("rejected_items", 0):
        return []
    if len(items) == 1:
        return items
    half = len(items) // 2
    return await _find_rejected(items[:half]) + await _find_rejected(items[half:])


def _sample_row(it: dict) -> bytes:
    d = dict(it)
    if isinstance(d.get("analysis"), dict):
        d["analysis"] = {k: v for k, v in d["analysis"].items() if k != "embedding"}
    return orjson.dumps(d, default=str)


def _sample(valid: list):
    global _sample_left
    rows = []
    for it in valid:
        if len(rows) >= _sample_left:
            break
        try:
            item = it["item"]
            if SAMPLE_LANG and str(item.get("language", "")).lower() != SAMPLE_LANG:
                continue
            if SAMPLE_DOMAIN and str(item.get("domain", "")).lower() != SAMPLE_DOMAIN:
                continue
            rows.append(_sample_row(it))
        except Exception:
            continue
    if rows and spool.enabled:
        try:
            with open(os.path.join(SPOOL_DIR, "sample.log"), "ab") as f:
                f.write(b"\n".join(rows) + b"\n")
            _sample_left -= len(rows)
        except OSError as e:
            log.error(f"не удалось записать sample.log: {e}")


def _probe_row(i: Item) -> bytes:
    d = orjson.loads(i.data)
    if isinstance(d.get("analysis"), dict):
        d["analysis"].pop("embedding", None)         # длинный, для разбора не нужен
    return orjson.dumps(d, default=str)


async def _probe(items: list):
    async with _probe_sem:
        try:
            bad = await _find_rejected(items)
            rows = []
            for i in bad:
                rows.append(_probe_row(i))
                log.warning(f"🔎 сервер отклоняет: {i.domain} {i.eid} {str(orjson.loads(i.data).get('item', {}).get('url'))[:120]}")
            if rows and spool.enabled:
                with open(os.path.join(SPOOL_DIR, "rejected_probe.log"), "ab") as f:
                    f.write(b"\n".join(rows) + b"\n")
            log.info(f"🔎 проба: из {len(items)} отклонено {len(bad)}")
        except Exception:
            log.exception("ошибка пробы отклонённых")


def _status(res) -> str:
    if not isinstance(res, dict):
        return "not_sent"
    if res.get("rejected_items", 0):
        return "rejected"
    if res.get("duplicate_items", 0):
        return "duplicate"
    return "accepted" if res.get("filtered_items", 0) else "unknown"


async def _classify_send(chunk: list):
    global _classify_left
    n = min(len(chunk), _classify_left)
    head, tail = chunk[:n], chunk[n:]
    _classify_left -= n
    sem = asyncio.Semaphore(4)
    rows = []

    async def one(it: Item):
        async with sem:
            out: list = []
            await _send_chunk([it], outcome=out)
            row = orjson.loads(_probe_row(it))
            rows.append(orjson.dumps({"status": _status(out[0] if out else None), **row}, default=str))

    await asyncio.gather(*(one(it) for it in head))
    if rows and spool.enabled:
        try:
            with open(os.path.join(SPOOL_DIR, "classified.log"), "ab") as f:
                f.write(b"\n".join(rows) + b"\n")
        except OSError as e:
            log.error(f"не удалось записать classified.log: {e}")
    log.info(f"🔬 классификация: {n} элементов по одному, осталось {_classify_left}")
    if tail:
        await _send_chunk(tail)


async def _worker():
    while True:
        while not _queue.size:
            _queue.wake.clear()
            await _queue.wake.wait()
        chunk = _queue.take()
        token = object()
        _inflight[token] = chunk        # при отмене чанк остаётся здесь и уходит в спул
        try:
            if _classify_left and chunk[0].domain == CLASSIFY_DOMAIN:
                await _classify_send(chunk)
            else:
                await _send_chunk(chunk)
        except Exception:
            log.exception("ошибка отправки чанка")
            if not await _to_spool(chunk):
                _lose(chunk)
        del _inflight[token]


async def _replayer():
    """Досылает спул по одному файлу, старые первыми; файл удаляется только после успеха."""
    delay = 1.0
    while True:
        await asyncio.sleep(delay)
        delay = max(delay, SPOOL_RETRY_S)
        files = spool.files()
        if _stop_reason or not files:
            delay = SPOOL_RETRY_S
            continue
        try:
            items, now = [], time.time()
            for line in spool.load(files[0]):
                try:
                    it = make_item(orjson.loads(line))
                except orjson.JSONDecodeError:
                    continue
                if VALIDATE and VALIDATE_MAX_AGE and it.created and now - it.created > VALIDATE_MAX_AGE:
                    _stats["items_expired"] += 1
                else:
                    items.append(it)
            if not items or await _send_chunk(items, replay=True):
                spool.remove(files[0])
                delay = 0.1
            else:
                delay = min(300.0, delay * 2)
        except Exception:
            log.exception("ошибка досылки из спула")


def start_workers():
    _bg_tasks.extend(asyncio.create_task(_worker()) for _ in range(UPLOAD_CONCURRENCY_EFFECTIVE))
    _bg_tasks.append(asyncio.create_task(_replayer()))


async def stop_workers(drain: float):
    """Даём очереди уйти; что не успело — на диск, чтобы досослать после рестарта."""
    deadline = time.monotonic() + drain
    while (_queue.size or _inflight) and time.monotonic() < deadline:
        await asyncio.sleep(0.05)
    for t in _bg_tasks:
        t.cancel()
    await asyncio.gather(*_bg_tasks, return_exceptions=True)
    _bg_tasks.clear()
    left = list(_inflight.values())
    _inflight.clear()
    while _queue.size:
        left.append(_queue.take())
    for chunk in left:
        if not await _to_spool(chunk):
            _lose(chunk)
    if left:
        log.warning(f"остановка: не отправлено {sum(map(len, left))} элементов (спул {'включён' if spool.enabled else 'выключен'})")


async def handle_commit(request: web.Request) -> web.Response:
    try:
        items = orjson.loads(await request.read())
    except Exception as e:
        return web.Response(text=f"bad json: {e}", status=400)

    if not isinstance(items, list):
        return web.Response(text="expected array", status=400)

    _trace_items("t_in", items)
    n = len(items)
    _stats["batches_received"] += 1
    _stats["items_received"] += n
    valid = validate_batch(items)
    dropped = n - len(valid)
    if dropped:
        _stats["items_dropped_validation"] += dropped
        log.warning(f"🧹 валидация: отброшено {dropped} из {n}")
    if _sample_left:
        _sample(valid)
    ready = []
    for it in valid:
        item = make_item(it)
        if _remember(item.key):
            ready.append(item)
        else:
            _stats["items_dup_recent"] += 1
    log.info(f"📥 Батч получен: {n} элементов" + (f" (к отправке {len(ready)})" if len(ready) != n else ""))
    if _stop_reason:
        _lose(ready)
    else:
        _queue.put(ready)
        while _queue.size > QUEUE_MAX_ITEMS:
            chunk = _queue.take()
            if not await _to_spool(chunk):
                _lose(chunk)
    return web.Response(text="received", status=200)


def _queue_snapshot() -> dict:
    files = spool.files()
    return {
        "queued_items": _queue.size,
        "inflight_uploads": len(_inflight),
        "spool_enabled": spool.enabled,
        "spool_files": len(files),
        "spool_evicted_files": spool.evicted,
        "reject_probes_left": _probe_left,
        "sample_left": _sample_left,
        "classify_left": _classify_left,
    }


async def handle_health(request: web.Request) -> web.Response:
    return web.json_response({
        "status": "ok" if not _stop_reason else "stopped",
        "stop_reason": _stop_reason or None,
        "main_address": MAIN_ADDRESS or "NOT SET",
        "upload_api": UPLOAD_API_URL,
        "route": routes.active_name(),
        "stats": _stats,
        "validation": _validation_snapshot(),
        "active_tasks": len(_inflight),
        "queue": _queue_snapshot(),
        "split": UPLOAD_SPLIT,
        "upload_concurrency": UPLOAD_CONCURRENCY_EFFECTIVE,
    })


async def handle_stats(request: web.Request) -> web.Response:
    return web.json_response({
        "status": "ok" if not _stop_reason else "stopped",
        "stop_reason": _stop_reason or None,
        "uptime_s": int(time.monotonic() - _started),
        "totals": _totals,
        "rate": _rates(),
        "domains": _dom_snapshot(),
        "domain_outcomes": {d: {"sent": r[0], "accepted": r[1], "rejected": r[2], "duplicates": r[3],
                               "rejected_pct": round(100 * r[2] / r[0], 1) if r[0] else 0,
                               "duplicates_pct": round(100 * r[3] / r[0], 1) if r[0] else 0}
                            for d, r in _dom_out.items()},
        "route": routes.active_name(),
        "stats": _stats,
        "validation": _validation_snapshot(),
        "active_tasks": len(_inflight),
        "queue": _queue_snapshot(),
    })


async def handle_routes(request: web.Request) -> web.Response:
    return web.json_response(routes.snapshot())


async def on_startup(app: web.Application):
    global _stop_reason
    app["route_task"] = asyncio.create_task(routes.run())
    if not await routes.wait_ready(30):
        log.error("⚠️ за 30с ни один маршрут не прошёл проверку; проверка продолжается в фоне")
    if not MAIN_ADDRESS:
        _stop_reason = "MAIN_ADDRESS не задан"
        log.error("❌ MAIN_ADDRESS не задан! Установи его в .env файле — выгрузка отключена")
    elif not _ADDR_RE.match(MAIN_ADDRESS):
        _stop_reason = "MAIN_ADDRESS некорректен (нужно 0x + 40 hex-символов)"
        log.error(f"❌ {_stop_reason} — выгрузка отключена, иначе API вернёт 400 на каждый батч")
    else:
        log.info(f"✅ Transactioneer запущен | address={MAIN_ADDRESS[:10]}...")
    start_workers()
    log.info(f"   Спул: {SPOOL_DIR if spool.enabled else 'выключен'} (файлов: {len(spool.files())})")
    log.info(f"   Upload API: {UPLOAD_API_URL}")
    log.info(f"   Порт: {TRANSACTIONEER_PORT} | max items/загрузка: {UPLOAD_MAX_ITEMS} | "
             f"validate={VALIDATE} max_age={VALIDATE_MAX_AGE}s | split={UPLOAD_SPLIT} "
             f"concurrency={UPLOAD_CONCURRENCY_EFFECTIVE}")


async def on_cleanup(app: web.Application):
    await stop_workers(DRAIN_SECONDS)
    task = app.get("route_task")
    if task:
        task.cancel()
    await routes.close()


app = web.Application(client_max_size=500 * 1024 * 1024)
app.router.add_post("/commit", handle_commit)
app.router.add_get("/", handle_health)
app.router.add_get("/health", handle_health)
app.router.add_get("/stats", handle_stats)
app.router.add_get("/routes", handle_routes)
app.on_startup.append(on_startup)
app.on_cleanup.append(on_cleanup)

if __name__ == "__main__":
    web.run_app(app, host="0.0.0.0", port=TRANSACTIONEER_PORT, print=None)
