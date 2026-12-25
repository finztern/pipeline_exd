import asyncio
import gc
import hashlib
import json
import logging
import os
import re
import sys
import time
import zlib
from collections import Counter, deque
from datetime import datetime, timezone
from itertools import islice
from urllib.parse import urljoin

import aiohttp
import orjson
from aiohttp import web
from gpu_pool import GpuPool, parse_urls
from langdetect import DetectorFactory, LangDetectException
from langdetect import detector_factory as _ldf

DetectorFactory.seed = 0
LANGDETECT_TRIALS = max(1, int(os.getenv("LANGDETECT_TRIALS", "7")))
_ld_loaded = False


def _ld_ready() -> None:
    """Профили langdetect занимают ~64 МБ RSS: грузим только когда детектор реально нужен."""
    global _ld_loaded
    if not _ld_loaded:
        _ldf.init_factory()
        _ld_loaded = True


logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [collector] %(levelname)s %(message)s",
    handlers=[logging.StreamHandler(sys.stdout)],
)
log = logging.getLogger(__name__)
# fast-langdetect пишет INFO-строку на каждый текст длиннее 80 символов, aiohttp.access — на каждый запрос
logging.getLogger("fast_langdetect").setLevel(logging.WARNING)

UPIPE_URL           = os.getenv("UPIPE_URL", "http://127.0.0.1:5981/")
COLLECTOR_PORT      = int(os.getenv("COLLECTOR_PORT", "9000"))
MIN_TEXT_LEN        = int(os.getenv("MIN_TEXT_LEN", "20"))
MAX_TEXT_LEN        = int(os.getenv("MAX_TEXT_LEN", "20000"))
MAX_OLDNESS_SECONDS = int(os.getenv("MAX_OLDNESS_SECONDS", "86400"))
MAX_FUTURE_SECONDS  = int(os.getenv("MAX_FUTURE_SECONDS", "300"))
LANG_FILTER         = os.getenv("LANG_FILTER", "en").strip().lower()
BPIPE_URLS          = [u.strip() for u in os.getenv("BPIPE_URLS", "http://bpipe:7995/").split(",") if u.strip()]
UPIPE_QUEUE_LIMIT   = int(os.getenv("UPIPE_QUEUE_LIMIT", "200"))
QUEUE_LOW_FILL      = float(os.getenv("QUEUE_LOW_FILL", "0.2"))
QUEUE_HIGH_FILL     = float(os.getenv("QUEUE_HIGH_FILL", "0.7"))
FOREIGN_FORWARD_URL = os.getenv("FOREIGN_FORWARD_URL", "").strip()

TRANSLATE             = os.getenv("TRANSLATE", "false").lower() == "true"
TRANSLATOR_URL        = os.getenv("TRANSLATOR_URL", "http://translator:8003/")
TRANSACTIONEER_URL    = os.getenv("TRANSACTIONEER_URL", "http://transactioneer:8002/")
TRANSLATE_MAX_CHARS   = int(os.getenv("TRANSLATE_MAX_CHARS", "2000"))
TRANSLATE_BUSY_FILL   = float(os.getenv("TRANSLATE_BUSY_FILL", "0.9"))
TRANSLATE_POLL_SEC    = float(os.getenv("TRANSLATE_POLL_SECONDS", "1.0"))
LANG_CONFIDENCE       = float(os.getenv("LANG_CONFIDENCE_THRESHOLD", "0.90"))
LOW_CONF_ROUTE        = os.getenv("LOW_CONF_ROUTE", "true").lower() == "true"
LOW_CONF_MIN          = float(os.getenv("LANG_LOW_CONF_MIN", "0.5"))

# Бэкенд определения языка: langdetect (по умолчанию, как было) | fasttext | shadow | hybrid
# hybrid: fastText решает, если уверен (>= LANG_FT_TRUST), иначе langdetect (как раньше). Рекомендуемый режим.
# shadow: решения принимает langdetect, fastText считается параллельно, расхождения видны в /stats (lang_detect).
LANG_BACKEND          = os.getenv("LANG_BACKEND", "langdetect").strip().lower()
# У fastText своя калибровка уверенности (ниже, чем у langdetect на коротких/редких языках),
# поэтому пороги отдельные. Стартовые значения; подбираются по /stats в режиме shadow.
FT_CONFIDENCE         = float(os.getenv("LANG_FT_CONFIDENCE", "0.80"))
FT_LOW_CONF_MIN       = float(os.getenv("LANG_FT_LOW_CONF_MIN", "0.40"))

EN_RESCUE_MIN_HITS  = int(os.getenv("EN_RESCUE_MIN_HITS", "2"))
EN_RESCUE_RATIO     = float(os.getenv("EN_RESCUE_RATIO", "0.15"))
# Короткие тексты детектор языка угадывает плохо (английское "Kindly dm me" -> de/so/cy), и их «перевод» чаще всего
# совпадает с оригиналом — GPU зря тратит время, а элемент всё равно отбрасывается. Тексты короче N символов,
# которые детектор счёл иностранными, перестают отправляться на перевод (0 = выключено, как раньше).
# Подобрать N помогает translator_gpu /stats -> by_len (доля identical по длине).
SHORT_FOREIGN_CHARS = int(os.getenv("SHORT_FOREIGN_CHARS", "0"))

_ft = None
if LANG_BACKEND not in ("langdetect", "fasttext", "shadow", "hybrid"):
    log.warning(f"LANG_BACKEND={LANG_BACKEND!r} неизвестен, использую langdetect")
    LANG_BACKEND = "langdetect"
if LANG_BACKEND in ("fasttext", "shadow", "hybrid"):
    try:
        import lang_ft as _ft
        _ft.detect("warm up the fasttext model")
    except Exception as _e:  # нет пакета/модели -> безопасный откат на langdetect
        log.error(f"fastText недоступен ({_e!r}), LANG_BACKEND -> langdetect")
        _ft = None
        LANG_BACKEND = "langdetect"
# пороги, реально применяемые к уверенности выбранного бэкенда
CONF_EFF         = FT_CONFIDENCE if LANG_BACKEND == "fasttext" else LANG_CONFIDENCE
LOW_CONF_MIN_EFF = FT_LOW_CONF_MIN if LANG_BACKEND == "fasttext" else LOW_CONF_MIN

# hybrid: порог, с которого верим fastText (на реальных примерах при >=0.5 он был прав, ниже 0.5 путает короткие тексты)
LANG_FT_TRUST     = float(os.getenv("LANG_FT_TRUST", "0.5"))
# каждый N-й вызов в hybrid считаем оба детектора и пишем расхождение в /stats (lang_detect); 0 = выключено
LANG_AUDIT_EVERY  = int(os.getenv("LANG_AUDIT_EVERY", "100"))
# Очистка текста перед определением языка (media-маркеры Reddit, URL, упоминания).
# auto = включена для hybrid/fasttext, выключена для langdetect/shadow (чтобы их поведение не менялось)
_lc = os.getenv("LANG_CLEAN", "auto").strip().lower()
LANG_CLEAN_ON = _lc in ("1", "true", "yes", "on") or (_lc == "auto" and LANG_BACKEND in ("hybrid", "fasttext"))
# Тексты, где кроме ссылок/media-маркеров нет букв (напр. '<image> ‹‹media›› https://i.redd.it/x.gif'):
# drop = отбросить без GPU (сейчас они уходят на перевод и там отбрасываются как identical), pass = пропустить как есть
LANG_NEUTRAL_ACTION      = os.getenv("LANG_NEUTRAL_ACTION", "drop").strip().lower()
LANG_NEUTRAL_MIN_LETTERS = int(os.getenv("LANG_NEUTRAL_MIN_LETTERS", "2"))

GPU_TRANSLATOR_URL  = os.getenv("GPU_TRANSLATOR_URL", "").strip()
GPU_ROUTE_REASONS   = {r.strip() for r in os.getenv("GPU_ROUTE_REASONS", "queue_full").split(",") if r.strip()}
GPU_RETRY_SECONDS   = float(os.getenv("GPU_RETRY_SECONDS", "2"))
GPU_BACKEND         = os.getenv("TRANSLATE_BACKEND", "cpu").strip().lower() == "gpu" and bool(GPU_TRANSLATOR_URL)
if GPU_BACKEND:
    TRANSLATOR_URL = (parse_urls(GPU_TRANSLATOR_URL) or [GPU_TRANSLATOR_URL])[0]     # адресов может быть несколько, см. GPU_POOL

URL_DEDUP_MODE      = os.getenv("URL_DEDUP_MODE", "shadow").strip().lower()
URL_DEDUP_API       = os.getenv("URL_DEDUP_API", "https://url-check.exorde.network").rstrip("/")
# Все внешние запросы collector (проверка URL в API Exorde) идут через VPN: URL_DEDUP_PROXY=http://vpn:1081;
# при VPN_MANAGED=true по умолчанию HUB_HTTP_URL (или http://vpn:1081)
URL_DEDUP_PROXY     = os.getenv("URL_DEDUP_PROXY", "").strip() or (
    os.getenv("HUB_HTTP_URL", "").strip() or "http://vpn:1081"
    if os.getenv("VPN_MANAGED", "false").lower() in ("1", "true", "yes") else "")
URL_DEDUP_BATCH     = max(1, int(os.getenv("URL_DEDUP_BATCH", "48")))
URL_DEDUP_WORKERS   = max(1, int(os.getenv("URL_DEDUP_WORKERS", "4")))
URL_DEDUP_FLUSH_SEC = float(os.getenv("URL_DEDUP_FLUSH_SECONDS", "0.1"))
URL_DEDUP_TIMEOUT   = float(os.getenv("URL_DEDUP_TIMEOUT_SECONDS", "5"))
URL_DEDUP_WAIT      = float(os.getenv("URL_DEDUP_WAIT_SECONDS", "3"))
URL_DEDUP_QUEUE_MAX = int(os.getenv("URL_DEDUP_QUEUE_MAX", "20000"))
URL_DEDUP_TTL       = float(os.getenv("URL_DEDUP_TTL_SECONDS", str(3 * 86400)))
URL_DEDUP_CACHE_MAX = int(os.getenv("URL_DEDUP_CACHE_MAX", "200000"))
URL_LOCAL_DEDUP     = os.getenv("URL_LOCAL_DEDUP", "true").lower() == "true"
URL_DEDUP_DOMAINS   = [d.strip().lower() for d in os.getenv("URL_DEDUP_DOMAINS", "").split(",") if d.strip()]

# --- NSFW и закрытые сообщества: собирать нельзя (hard rule Exorde, за нарушение — бан) ---
# 1) парсер может прислать флаг over_18/nsfw — такой элемент отбрасывается сразу (почти бесплатно);
# 2) reddit.com — режим NSFW_REDDIT_MODE:
#      check — (по умолчанию) collector сам проверяет: у комментариев флага нет, поэтому статус сабреддита берётся
#              из about.json и кэшируется (один запрос на новый сабреддит, не на каждый элемент);
#      skip  — collector Reddit не проверяет (NSFW должны отсекать сами парсеры). Флаг over_18, если парсер
#              его всё же прислал, по-прежнему учитывается — это бесплатно.
#    Если в режиме check статус узнать не удалось — NSFW_UNKNOWN_ACTION: pass (пропустить, счётчик
#    nsfw_unknown в /health) | drop (отбросить).
_TRUE = ("1", "true", "yes", "on")
NSFW_FILTER         = os.getenv("NSFW_FILTER", "true").lower() in _TRUE
NSFW_REDDIT_MODE    = os.getenv("NSFW_REDDIT_MODE", "check").strip().lower()
if NSFW_REDDIT_MODE not in ("check", "skip"):
    logging.getLogger(__name__).warning(f"NSFW_REDDIT_MODE={NSFW_REDDIT_MODE!r} неизвестен, использую check")
    NSFW_REDDIT_MODE = "check"
NSFW_UNKNOWN_ACTION = os.getenv("NSFW_UNKNOWN_ACTION", "pass").strip().lower()
NSFW_ABOUT_URL      = os.getenv("NSFW_ABOUT_URL", "https://www.reddit.com/r/{sub}/about.json")
NSFW_PROXY          = os.getenv("NSFW_PROXY", "").strip() or URL_DEDUP_PROXY
NSFW_CACHE_TTL      = float(os.getenv("NSFW_CACHE_TTL_SECONDS", "86400"))
NSFW_UNKNOWN_TTL    = float(os.getenv("NSFW_UNKNOWN_TTL_SECONDS", "120"))
NSFW_TIMEOUT        = float(os.getenv("NSFW_LOOKUP_TIMEOUT_SECONDS", "3"))
NSFW_CONCURRENCY    = max(1, int(os.getenv("NSFW_LOOKUP_CONCURRENCY", "4")))
NSFW_CACHE_MAX      = max(1000, int(os.getenv("NSFW_CACHE_MAX", "50000")))

LANG_ALIASES = {"zh-cn": "zh", "zh-tw": "zt", "no": "nb"}

# Слова, не пересекающиеся с de/nl/af/da/no/sv/romance — langdetect часто принимает короткий en за cy/af/so/tl/nl и т.п.
_EN_WORDS = frozenset(
    "the and you that this with have but they what from your just like about would there their "
    "been were them because really when who its our how then also only which not are "
    "i'm it's don't that's can't you're i've i'll they're we're isn't didn't doesn't".split()
)
_WORD_RE = re.compile(r"[a-z']+")
_STRIP_RE = re.compile(r"https?://\S+|@\w+|#\w+")
# хвост со ссылками, который не нужно переводить: прежний "\n--url\n--url" и формат A гайда "текст -- url1 url2"
_LINKS_TAIL_RE = re.compile(r"(?:\s+--https?://\S+)+\s*$|\s+--\s+https?://\S+(?:\s+https?://\S+)*\s*$")

_seen_ids: set = set()          # хеши external_id (int вместо строк: в разы меньше памяти)
_seen_order: deque = deque()    # порядок вставки для вытеснения самых старых
_DEDUP_MAX_SIZE = 100_000
_started = time.time()

_stats = {
    "received": 0, "forwarded": 0, "filtered_old": 0, "filtered_dup": 0, "filtered_lang": 0,
    "foreign_sent": 0, "to_translate": 0, "truncated": 0, "errors": 0, "dropped": 0,
    "to_gpu": 0, "gpu_failed": 0, "filtered_time": 0, "rescued_en": 0, "filtered_url_dup": 0, "filtered_url_local": 0,
    "low_conf_routed": 0, "lang_neutral": 0,
    "filtered_nsfw": 0, "nsfw_unknown": 0, "filtered_short_foreign": 0, "nsfw_lookups": 0, "nsfw_lookup_errors": 0,
}
_dom_buckets: deque = deque()
_dom_totals = {"r": Counter(), "f": Counter()}
_DOM_MAX = 1000
_dom_out: dict = {}     # домен -> Counter исходов _process_item (OK, filtered_old, filtered_lang, ...)
_langs_seen: Counter = Counter()
_foreign_reasons: Counter = Counter()
_tr_state = {"ok": False, "fill": 1.0, "qmax": 1, "installed": frozenset()}
_session: aiohttp.ClientSession | None = None
_bg_tasks: set = set()
_gpu_down_until = 0.0

_url_pending: deque = deque()
_url_evt: asyncio.Event | None = None


class _HashLRU:
    """url -> timestamp, ключ — hash(url) (int), вытеснение пачкой по 10% самых старых."""
    __slots__ = ("d",)

    def __init__(self):
        self.d: dict = {}

    def get(self, key, default=None):
        return self.d.get(hash(key), default)

    def __contains__(self, key) -> bool:
        return hash(key) in self.d

    def __len__(self) -> int:
        return len(self.d)

    def add(self, key, value, limit: int) -> None:
        d = self.d
        h = hash(key)
        d.pop(h, None)      # перевставка = «самый свежий»
        d[h] = value
        if len(d) > limit:
            for k in list(islice(d, max(1, limit // 10))):
                del d[k]


_known_dups = _HashLRU()
_sent_urls = _HashLRU()
_url_dom: dict = {}
_url_stats = {
    "queued": 0, "checked": 0, "duplicates": 0, "requests": 0, "errors": 0, "format_errors": 0,
    "overflow": 0, "timeouts": 0, "cache_hits": 0, "self_dups": 0, "unmatched": 0,
    "total_ms": 0.0, "last_ms": 0.0, "sample": None, "last_error": None,
}


def _dom_record(domain: str, kind: str):
    domain = (domain or "unknown").strip().lower()[:100] or "unknown"
    if domain not in _dom_totals["r"] and len(_dom_totals["r"]) >= _DOM_MAX:
        domain = "other"
    minute = int(time.time() // 60)
    if not _dom_buckets or _dom_buckets[-1][0] != minute:
        _dom_buckets.append((minute, {"r": Counter(), "f": Counter()}))
        while _dom_buckets and _dom_buckets[0][0] <= minute - 60:
            _dom_buckets.popleft()
    _dom_buckets[-1][1][kind][domain] += 1
    _dom_totals[kind][domain] += 1


def _dom_outcome(domain: str, outcome: str):
    domain = (domain or "unknown").strip().lower()[:100] or "unknown"
    row = _dom_out.get(domain)
    if row is None:
        if len(_dom_out) >= _DOM_MAX:
            domain = "other"
        row = _dom_out.setdefault(domain, Counter())
    row[outcome] += 1


def _dom_snapshot() -> dict:
    now_min = int(time.time() // 60)
    up = max(60.0, time.time() - _started)
    wins = {}
    for name, m in (("10m", 10), ("30m", 30), ("60m", 60)):
        r, f = Counter(), Counter()
        for mi, d in _dom_buckets:
            if mi > now_min - m:
                r.update(d["r"])
                f.update(d["f"])
        wins[name] = {"r": dict(r), "f": dict(f), "window_s": int(min(m * 60, up))}
    return {"totals": {"r": dict(_dom_totals["r"]), "f": dict(_dom_totals["f"])}, "windows": wins,
            "outcomes": {d: dict(c) for d, c in _dom_out.items()}}


def _norm_lang(lang: str) -> str:
    return LANG_ALIASES.get(lang, lang.split("-")[0])


def _split_links(content: str) -> tuple[str, str]:
    if "--http" not in content and " -- http" not in content:     # быстрый путь: без этих литералов regex не совпадёт
        return content, ""
    m = _LINKS_TAIL_RE.search(content)
    if not m:
        return content, ""
    return content[:m.start()], m.group().rstrip()


def _hash_author(author: str) -> str:
    if not author:
        return ""
    return hashlib.sha1(author.encode("utf-8")).hexdigest()


def _looks_english(text: str) -> bool:
    words = _WORD_RE.findall(_STRIP_RE.sub(" ", text.lower()))
    if len(words) < 4:
        return False
    hits = sum(1 for w in words if w in _EN_WORDS)
    return hits >= EN_RESCUE_MIN_HITS and hits / len(words) >= EN_RESCUE_RATIO


async def forward_to_upipe(item: dict) -> bool:
    global _session
    if _session is None:
        return False
    try:
        async with _session.post(UPIPE_URL, data=orjson.dumps(item),
                                  headers={"Content-Type": "application/json"}) as resp:
            if 200 <= resp.status < 300:
                return True
            log.warning(f"upipe ответил {resp.status}")
            return False
    except aiohttp.ClientConnectorError:
        log.error(f"❌ upipe недоступен: {UPIPE_URL}")
        return False
    except Exception as e:
        log.debug(f"Ошибка пересылки: {e}")
        return False


async def _send_foreign(item: dict):
    try:
        async with _session.post(FOREIGN_FORWARD_URL, data=orjson.dumps(item),
                                  headers={"Content-Type": "application/json"},
                                  timeout=aiohttp.ClientTimeout(total=5)) as resp:
            await resp.read()
    except Exception as e:
        log.debug(f"foreign forward error: {e}")


def _forward_foreign(item: dict):
    if not FOREIGN_FORWARD_URL or _session is None:
        return
    _stats["foreign_sent"] += 1
    task = asyncio.create_task(_send_foreign(item))
    _bg_tasks.add(task)
    task.add_done_callback(_bg_tasks.discard)


def _gpu_route_ok(reason: str | None) -> bool:
    return GPU_POOL.enabled and reason in GPU_ROUTE_REASONS and GPU_POOL.available()


async def _send_gpu(item: dict, raw_item: dict):
    lang = _norm_lang(str(item.get("detected_lang") or "")) or None
    if await GPU_POOL.post(_session, orjson.dumps(item), lang) == "ok":
        return
    _stats["gpu_failed"] += 1
    _stats["to_gpu"] -= 1
    _forward_foreign(raw_item)


def _forward_gpu(item: dict, raw_item: dict):
    _stats["to_gpu"] += 1
    task = asyncio.create_task(_send_gpu(item, raw_item))
    _bg_tasks.add(task)
    task.add_done_callback(_bg_tasks.discard)


def _parse_created_at(created_at_str: str) -> datetime | None:
    if not created_at_str:
        return None
    try:
        dt = datetime.fromisoformat(str(created_at_str).strip().replace("Z", "+00:00"))
    except (ValueError, TypeError):
        return None
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc)


def _fmt_created_at(dt: datetime) -> str:
    # формат эталонных примеров гайда Exorde: ISO 8601 UTC с Z, без долей секунды
    return f"{dt.year:04d}-{dt.month:02d}-{dt.day:02d}T{dt.hour:02d}:{dt.minute:02d}:{dt.second:02d}Z"


def _detect_lang_ld(content: str) -> tuple[str | None, float]:
    _ld_ready()
    try:
        d = _ldf._factory.create()
        d.n_trial = LANGDETECT_TRIALS
        d.append(content)
        res = d.get_probabilities()
    except LangDetectException:
        return None, 0.0
    if not res:
        return None, 0.0
    return res[0].lang, float(res[0].prob)


# --- очистка текста перед определением языка ---
_MEDIA_RE = re.compile(r"\u2039\u2039media\u203a\u203a.*?\u2039\u2039/media\u203a\u203a", re.S)     # ‹‹media›› ... ‹‹/media››
_LINKISH_RE = re.compile(r"\u2039\u2039/?media\u203a\u203a|</?[A-Za-z][A-Za-z0-9_-]{0,20}>|(?:https?://|www\.)\S+", re.I)
_TAG_RE = re.compile(r"</?[A-Za-z][A-Za-z0-9_-]{0,20}>")
_URL_RE = re.compile(r"(?:https?://|www\.)\S+", re.I)
_MENTION_RE = re.compile(r"@[\w.]+")
_SPACES_RE = re.compile(r"\s+")


_CLEAN_TRIGGER_RE = re.compile(r"[\u2039<@#]|://|www\.", re.I)


def _clean_for_lang(content: str) -> str:
    if _CLEAN_TRIGGER_RE.search(content) is None:   # нечего вырезать: один проход вместо пяти
        return " ".join(content.split())
    t = _MEDIA_RE.sub(" ", content)
    t = t.replace("\u2039\u2039media\u203a\u203a", " ").replace("\u2039\u2039/media\u203a\u203a", " ")
    t = _TAG_RE.sub(" ", t)
    t = _URL_RE.sub(" ", t)
    t = _MENTION_RE.sub(" ", t)
    t = t.replace("#", " ")
    return " ".join(t.split())


def _is_link_only(content: str) -> bool:
    """Текст состоит из ссылок/media-маркеров, букв почти нет (языка у такого текста нет)."""
    if not _LINKISH_RE.search(content):
        return False
    return sum(1 for c in _clean_for_lang(content) if c.isalpha()) < LANG_NEUTRAL_MIN_LETTERS


# --- сравнение langdetect и fastText (shadow и аудит в hybrid; только счётчики, на решения не влияет) ---
_shadow: Counter = Counter()
_shadow_pairs: Counter = Counter()
_shadow_hist = {"agree": Counter(), "disagree": Counter()}
_hyb: Counter = Counter()   # счётчики режима hybrid


def _shadow_record(content: str, ld_lang, ld_prob: float, ld_us: float, ft_lang, ft_prob: float, ft_us: float) -> None:
    _shadow["n"] += 1
    _shadow["ld_us"] += ld_us
    _shadow["ft_us"] += ft_us
    bucket = f"{min(int(ft_prob * 10), 9) / 10:.1f}"
    if ld_lang == ft_lang:
        _shadow["agree"] += 1
        _shadow_hist["agree"][bucket] += 1
        return
    _shadow_hist["disagree"][bucket] += 1
    _shadow_pairs[f"{ld_lang}->{ft_lang}"] += 1
    if ld_lang == "en":
        _shadow["ld_en_ft_other"] += 1
    elif ft_lang == "en":
        _shadow["ld_other_ft_en"] += 1
    _shadow["disagree"] += 1
    if _shadow["disagree"] % 100 == 1:
        log.info(f"🧪 lang-shadow: langdetect={ld_lang}({ld_prob:.2f}) fasttext={ft_lang}({ft_prob:.2f}) {content[:80]!r}")


def _shadow_compare(content: str, ld_lang, ld_prob: float, ld_us: float) -> None:
    text = _clean_for_lang(content)
    t0 = time.perf_counter()
    try:
        ft_lang, ft_prob = _ft.detect(text) if text else (None, 0.0)
    except Exception:
        _shadow["ft_errors"] += 1
        return
    _shadow_record(content, ld_lang, ld_prob, ld_us, ft_lang, ft_prob, (time.perf_counter() - t0) * 1e6)


def _shadow_report() -> dict:
    n = _shadow["n"] or 1
    rep = {
        "backend": LANG_BACKEND,
        "n": _shadow["n"],
        "agree_pct": round(100 * _shadow["agree"] / n, 2),
        "ld_en_ft_other": _shadow["ld_en_ft_other"],
        "ld_other_ft_en": _shadow["ld_other_ft_en"],
        "ft_errors": _shadow["ft_errors"],
        "avg_us": {"langdetect": round(_shadow["ld_us"] / n, 1), "fasttext": round(_shadow["ft_us"] / n, 1)},
        "top_disagreements": _shadow_pairs.most_common(25),
        "ft_prob_hist": {k: dict(sorted(v.items())) for k, v in _shadow_hist.items()},
        "thresholds": {"conf": CONF_EFF, "low_conf_min": LOW_CONF_MIN_EFF},
        "clean": LANG_CLEAN_ON,
    }
    if LANG_BACKEND == "hybrid":
        hn = _hyb["n"] or 1
        rep["hybrid"] = {
            "calls": _hyb["n"],
            "ft_decided_pct": round(100 * _hyb["ft"] / hn, 2),
            "ld_fallback_pct": round(100 * _hyb["ld"] / hn, 2),
            "avg_call_us": round(_hyb["us"] / hn, 1),
            "trust": LANG_FT_TRUST,
            "audit_every": LANG_AUDIT_EVERY,
            "note": "n/agree_pct/top_disagreements/ft_prob_hist считаются по аудит-выборке (1 из audit_every), где работали оба детектора",
        }
    return rep


def _ft_prob_to_ld_scale(p: float) -> float:
    """Уверенность fastText -> шкала langdetect, чтобы существующие пороги (LANG_CONFIDENCE / LANG_LOW_CONF_MIN) работали как задумано."""
    if p >= FT_CONFIDENCE:
        return 1.0
    if p >= FT_LOW_CONF_MIN:
        return (LOW_CONF_MIN + LANG_CONFIDENCE) / 2
    return max(0.0, LOW_CONF_MIN - 0.01)


def _detect_lang_hybrid(content: str) -> tuple[str | None, float]:
    t0 = time.perf_counter()
    text = _clean_for_lang(content)
    if not text:
        return None, 0.0
    _hyb["n"] += 1
    try:
        ft_t0 = time.perf_counter()
        ft_lang, ft_prob = _ft.detect(text)
        ft_us = (time.perf_counter() - ft_t0) * 1e6
    except Exception:
        _shadow["ft_errors"] += 1
        _hyb["ld"] += 1
        return _detect_lang_ld(text)
    if ft_lang is not None and ft_prob >= LANG_FT_TRUST:
        _hyb["ft"] += 1
        res = (ft_lang, _ft_prob_to_ld_scale(ft_prob))
        _hyb["us"] += (time.perf_counter() - t0) * 1e6      # до аудита: он не входит в среднюю стоимость вызова
        if LANG_AUDIT_EVERY > 0 and _hyb["n"] % LANG_AUDIT_EVERY == 0:   # выборочный аудит: что бы сказал langdetect
            l0 = time.perf_counter()
            ld_lang, ld_prob = _detect_lang_ld(text)
            _shadow_record(content, ld_lang, ld_prob, (time.perf_counter() - l0) * 1e6, ft_lang, ft_prob, ft_us)
        return res
    _hyb["ld"] += 1
    res = _detect_lang_ld(text)
    _hyb["us"] += (time.perf_counter() - t0) * 1e6
    return res


def _detect_lang(content: str) -> tuple[str | None, float]:
    if LANG_BACKEND == "hybrid":
        return _detect_lang_hybrid(content)
    text = _clean_for_lang(content) if LANG_CLEAN_ON else content
    if LANG_BACKEND == "fasttext":
        try:
            return _ft.detect(text) if text else (None, 0.0)
        except Exception:
            _shadow["ft_errors"] += 1
            return _detect_lang_ld(text)
    if LANG_BACKEND == "shadow":
        t0 = time.perf_counter()
        res = _detect_lang_ld(text)
        _shadow_compare(content, res[0], res[1], (time.perf_counter() - t0) * 1e6)
        return res
    return _detect_lang_ld(text)


def _translate_block_reason(lang: str, prob: float, length: int) -> str | None:
    if not TRANSLATE:
        return "translate_off"
    if not _tr_state["ok"]:
        return "translator_down"
    if prob < CONF_EFF:
        return "low_confidence"
    if length > TRANSLATE_MAX_CHARS:
        return "too_long"
    if _norm_lang(lang) not in _tr_state["installed"]:
        return "no_pack"
    if _tr_state["fill"] >= TRANSLATE_BUSY_FILL:
        return "queue_full"
    return None


async def _get_json(url: str) -> dict | None:
    try:
        async with _session.get(url, timeout=aiohttp.ClientTimeout(total=2)) as resp:
            if resp.status != 200:
                return None
            return await resp.json()
    except Exception:
        return None


async def _none():
    return None


def _gpu_installed(langs) -> frozenset:
    s = set(langs)
    if "zh" in s:
        s.add("zt")
    if "no" in s or "nb" in s:
        s.update(("no", "nb"))
    return frozenset(s)


GPU_POOL = GpuPool(GPU_TRANSLATOR_URL, GPU_RETRY_SECONDS, installed_fn=_gpu_installed, log=log)


async def _poll_gpu_pool():
    was_ok = None
    while True:
        await GPU_POOL.poll_once(_session)
        ok = GPU_POOL.any_ok()
        if ok:
            _tr_state["qmax"] = GPU_POOL.qmax()
            _tr_state["fill"] = GPU_POOL.best_fill()        # решение «очередь полна» по лучшему узлу
            _tr_state["installed"] = GPU_POOL.installed()
        _tr_state["ok"] = ok
        if ok != was_ok:
            if not ok:
                log.error("❌ ни один GPU-переводчик не доступен — non-en уходит на foreign")
            was_ok = ok
        await asyncio.sleep(TRANSLATE_POLL_SEC)


async def _poll_gpu_only():
    while True:
        await GPU_POOL.poll_once(_session)
        await asyncio.sleep(TRANSLATE_POLL_SEC)


async def _gpu_stats_all():
    """Сводная статистика всех переводчиков в виде одного (формат прежний, числа суммируются)."""
    datas = [d for d in await asyncio.gather(*[_get_json(urljoin(n.url, "stats")) for n in GPU_POOL.nodes]) if d]
    if not datas:
        return None
    agg = dict(datas[0])
    for k in ("queue", "bucket_items", "backlog"):
        agg[k] = sum(int(d.get(k, 0) or 0) for d in datas)
    rates = [d.get("rate_per_sec") for d in datas if isinstance(d.get("rate_per_sec"), dict)]
    if rates:
        agg["rate_per_sec"] = {w: round(sum(r.get(w, 0.0) for r in rates), 3) for w in rates[0]}
    agg["languages_count"] = max(int(d.get("languages_count", 0) or 0) for d in datas)
    return agg


async def _poll_translator():
    if GPU_BACKEND:
        await _poll_gpu_pool()
        return
    url = urljoin(TRANSLATOR_URL, "health")
    was_ok = None
    while True:
        data = await _get_json(url)
        if GPU_BACKEND:
            ok = bool(data and data.get("ready"))
            if ok:
                qmax = int(data.get("max") or 1)
                _tr_state["qmax"] = qmax
                _tr_state["fill"] = int(data.get("queue", 0)) / qmax
                _tr_state["installed"] = _gpu_installed(data.get("langs") or data.get("opus") or [])
        else:
            ok = bool(data and data.get("ready") and data.get("enabled"))
            if ok:
                _tr_state["fill"] = float(data.get("fill", 0.0))
                _tr_state["installed"] = frozenset(data.get("installed", []))
        _tr_state["ok"] = ok
        if ok != was_ok:
            if ok:
                log.info(f"✅ translator доступен, языки: {sorted(_tr_state['installed'])}")
            else:
                log.error(f"❌ translator недоступен: {url} — non-en уходит на foreign")
            was_ok = ok
        await asyncio.sleep(TRANSLATE_POLL_SEC)


def _bpipe_summary(bpipe_data: list) -> dict:
    live = [b for b in bpipe_data if b]
    queue = sum(b.get("queue", 0) for b in live)
    mx = sum(b.get("max", 0) for b in live)
    return {
        "queue": queue,
        "max": mx,
        "fill": round(queue / mx, 3) if mx else 0.0,
        "inflight": sum(b.get("inflight", 0) for b in live),
        "dropped": sum(b.get("dropped", 0) for b in live),
        "instances": len(BPIPE_URLS),
        "instances_up": len(live),
    }


async def handle_queue(request: web.Request) -> web.Response:
    upipe_data, *bpipe_data = await asyncio.gather(
        _get_json(urljoin(UPIPE_URL, "health")),
        *[_get_json(urljoin(u, "queue")) for u in BPIPE_URLS],
    )

    degraded = upipe_data is None or any(b is None or not b.get("ready") for b in bpipe_data)

    upipe_queue = int((upipe_data or {}).get("queue", 0))
    upipe_fill = upipe_queue / UPIPE_QUEUE_LIMIT if UPIPE_QUEUE_LIMIT else 0.0

    live = [b for b in bpipe_data if b]
    bpipe_queue = sum(b.get("queue", 0) for b in live)
    bpipe_max = sum(b.get("max", 0) for b in live)
    bpipe_inflight = sum(b.get("inflight", 0) for b in live)
    bpipe_fill = bpipe_queue / bpipe_max if bpipe_max else 0.0

    fill = max(upipe_fill, bpipe_fill)

    if degraded or fill >= QUEUE_HIGH_FILL:
        action = "slow_down"
    elif fill <= QUEUE_LOW_FILL:
        action = "speed_up"
    else:
        action = "hold"

    return web.json_response({
        "action": action,
        "fill": round(fill, 3),
        "low": QUEUE_LOW_FILL,
        "high": QUEUE_HIGH_FILL,
        "degraded": degraded,
        "upipe_queue": upipe_queue,
        "upipe_limit": UPIPE_QUEUE_LIMIT,
        "bpipe_queue": bpipe_queue,
        "bpipe_max": bpipe_max,
        "bpipe_inflight": bpipe_inflight,
        "bpipe_instances": len(BPIPE_URLS),
        "languages": len(_langs_seen),
    })


async def handle_stats(request: web.Request) -> web.Response:
    tr, upipe_data, tx, *bpipe_data = await asyncio.gather(
        (_gpu_stats_all() if GPU_BACKEND else _get_json(urljoin(TRANSLATOR_URL, "stats"))) if TRANSLATE else _none(),
        _get_json(urljoin(UPIPE_URL, "health")),
        _get_json(urljoin(TRANSACTIONEER_URL, "stats")),
        *[_get_json(urljoin(u, "queue")) for u in BPIPE_URLS],
    )
    tr = tr or {}
    if GPU_BACKEND and tr:
        rps = tr.get("rate_per_sec")
        tr = {
            **tr,
            "rate_per_sec": (rps.get("10m", 0.0) if isinstance(rps, dict) else (rps or 0.0)),
            "queue_max": GPU_POOL.qmax_total(),
            "fill": round(_tr_state["fill"], 3),
            "installed": sorted(_tr_state["installed"]),
            "installed_count": len(_tr_state["installed"]),
            "languages_translated_count": tr.get("languages_count", 0),
        }
    up_stats = (upipe_data or {}).get("stats", {})

    return web.json_response({
        "ts": int(time.time()),
        "uptime_s": int(time.time() - _started),
        "translate": {
            "enabled": TRANSLATE,
            "translator_up": bool(tr) if TRANSLATE else None,
            "rate_per_sec": tr.get("rate_per_sec", 0.0),
            "rate_window_s": tr.get("rate_window_s", 60),
            "translated_total": tr.get("stats", {}).get("translated", 0),
            "errors_total": tr.get("stats", {}).get("errors", 0),
            "queue": tr.get("queue", 0),
            "queue_max": tr.get("queue_max", 0),
            "fill": tr.get("fill", 0.0),
            "workers": tr.get("workers"),
            "installed": tr.get("installed", []),
            "sent_to_translator": _stats["to_translate"],
            "upipe_fallback_to_foreign": up_stats.get("translate_fallback", 0),
            "upipe_errors": up_stats.get("translate_errors", 0),
            "identical_dropped": up_stats.get("translate_identical", 0),
            "foreign_reasons": dict(_foreign_reasons),
            "gpu_sent_collector": _stats["to_gpu"],
            "gpu_sent_upipe": up_stats.get("gpu_sent", 0),
            "translators": GPU_POOL.snapshot(),
        },
        "languages": {
            "seen_count": len(_langs_seen),
            "seen": dict(_langs_seen),
            "translated_count": tr.get("languages_translated_count", 0),
            "installed_count": tr.get("installed_count", 0),
        },
        "lang_detect": _shadow_report() if LANG_BACKEND != "langdetect" else {"backend": "langdetect", "trials": LANGDETECT_TRIALS},
        "bpipe": _bpipe_summary(bpipe_data),
        "upipe": {"up": upipe_data is not None, "queue": (upipe_data or {}).get("queue", 0), "limit": UPIPE_QUEUE_LIMIT, "stats": up_stats},
        "exorde": tx or {"error": "transactioneer unavailable"},
        "collector": _stats,
        "domains": _dom_snapshot(),
    })


def _url_domain(url: str) -> str:
    try:
        host = url.split("/", 3)[2].lower()
    except IndexError:
        return ""
    return host[4:] if host.startswith("www.") else host


def _url_in_scope(domain: str) -> bool:
    if not URL_DEDUP_DOMAINS:
        return True
    d = (domain or "").lower()
    return any(d == x or d.endswith("." + x) for x in URL_DEDUP_DOMAINS)


def _lru_add(od: _HashLRU, key, value, limit: int):
    od.add(key, value, limit)


def _parse_dups(data):
    if isinstance(data, dict):
        for k in ("duplicates", "duplicate_urls", "duplicate", "urls", "data", "result"):
            if isinstance(data.get(k), list):
                data = data[k]
                break
        else:
            return None
    if not isinstance(data, list):
        return None
    return {u for u in data if isinstance(u, str)}


def _url_submit(url: str, want_result: bool):
    if len(_url_pending) >= URL_DEDUP_QUEUE_MAX:
        _url_stats["overflow"] += 1
        return None
    fut = asyncio.get_running_loop().create_future() if want_result else None
    _url_pending.append((url, fut))
    _url_stats["queued"] += 1
    _url_evt.set()
    return fut


async def _url_is_duplicate(url: str) -> bool:
    ts = _known_dups.get(url)
    if ts is not None and time.time() - ts < URL_DEDUP_TTL:
        _url_stats["cache_hits"] += 1
        return True
    fut = _url_submit(url, True)
    if fut is None:
        return False
    try:
        return await asyncio.wait_for(fut, URL_DEDUP_WAIT)
    except asyncio.TimeoutError:
        _url_stats["timeouts"] += 1
        return False


def _url_resolve(batch: list, dup_set: set):
    for url, fut in batch:
        if fut is not None and not fut.done():
            fut.set_result(url in dup_set)


async def _url_flush(batch: list):
    urls = list(dict.fromkeys(u for u, _ in batch))
    t0 = time.monotonic()
    dups = None
    try:
        async with _session.post(
            f"{URL_DEDUP_API}/v1/check",
            data=orjson.dumps({"urls": urls}),
            headers={"Content-Type": "application/json"},
            timeout=aiohttp.ClientTimeout(total=URL_DEDUP_TIMEOUT),
            proxy=URL_DEDUP_PROXY or None,
        ) as resp:
            body = await resp.read()
            if resp.status != 200:
                raise RuntimeError(f"HTTP {resp.status}: {body[:120]!r}")
        if _url_stats["sample"] is None:
            _url_stats["sample"] = body[:400].decode("utf-8", "replace")
        dups = _parse_dups(orjson.loads(body))
        if dups is None:
            _url_stats["format_errors"] += 1
            _url_stats["last_error"] = f"unexpected response: {body[:120]!r}"
    except Exception as e:
        _url_stats["errors"] += 1
        _url_stats["last_error"] = f"{type(e).__name__}: {e}"[:200]
    if dups is None:
        _url_resolve(batch, set())
        return
    ms = (time.monotonic() - t0) * 1000
    norm = {d.rstrip("/") for d in dups}
    dup_set = {u for u in urls if u in dups or u.rstrip("/") in norm}
    _url_stats["unmatched"] += len(norm - {u.rstrip("/") for u in urls})
    now = time.time()
    for u in urls:
        d = _url_domain(u)
        if d not in _url_dom and len(_url_dom) >= 200:
            d = "other"
        rec = _url_dom.setdefault(d, [0, 0, 0])
        rec[0] += 1
        if u in dup_set:
            rec[1] += 1
            if URL_DEDUP_MODE == "enforce":
                _lru_add(_known_dups, u, now, URL_DEDUP_CACHE_MAX)
            if u in _sent_urls:
                _url_stats["self_dups"] += 1
                rec[2] += 1
    _url_stats["requests"] += 1
    _url_stats["total_ms"] += ms
    _url_stats["last_ms"] = round(ms, 1)
    _url_stats["checked"] += len(urls)
    _url_stats["duplicates"] += len(dup_set)
    _url_resolve(batch, dup_set)
    if _url_stats["requests"] % 50 == 1:
        log.info(
            f"🔎 url-dedup {URL_DEDUP_MODE}: checked={_url_stats['checked']} dup={_url_stats['duplicates']} "
            f"pending={len(_url_pending)} last={ms:.0f}ms"
        )


async def _url_worker():
    while True:
        await _url_evt.wait()
        if len(_url_pending) < URL_DEDUP_BATCH:
            await asyncio.sleep(URL_DEDUP_FLUSH_SEC)
        batch = [_url_pending.popleft() for _ in range(min(URL_DEDUP_BATCH, len(_url_pending)))]
        if not _url_pending:
            _url_evt.clear()
        if batch:
            await _url_flush(batch)


def _url_dedup_snapshot() -> dict:
    st = _url_stats
    checked, reqs = st["checked"], st["requests"]
    top = sorted(_url_dom.items(), key=lambda kv: kv[1][0], reverse=True)[:15]
    return {
        "mode": URL_DEDUP_MODE,
        "workers": URL_DEDUP_WORKERS,
        "batch": URL_DEDUP_BATCH,
        "domains": URL_DEDUP_DOMAINS or "all",
        "pending": len(_url_pending),
        "queued": st["queued"],
        "checked": checked,
        "duplicates": st["duplicates"],
        "hit_rate": round(st["duplicates"] / checked, 4) if checked else None,
        "by_domain": {d: {"checked": c, "dups": k, "self": sf, "net_rate": round((k - sf) / c, 3) if c else None} for d, (c, k, sf) in top},
        "self_dups": st["self_dups"],
        "cache_hits": st["cache_hits"],
        "requests": reqs,
        "errors": st["errors"],
        "format_errors": st["format_errors"],
        "timeouts": st["timeouts"],
        "overflow": st["overflow"],
        "unmatched": st["unmatched"],
        "avg_ms": round(st["total_ms"] / reqs, 1) if reqs else None,
        "last_ms": st["last_ms"],
        "last_error": st["last_error"],
        "sample": st["sample"],
    }


_NSFW_FLAGS = ("over_18", "over18", "nsfw", "is_nsfw", "link_over_18")
_REDDIT_SUB_RE = re.compile(r"^https?://(?:[a-z0-9-]+\.)?reddit\.com/r/([A-Za-z0-9_]{2,40})(?:/|$)", re.I)
_NSFW_UA = "Mozilla/5.0 (X11; Linux x86_64; rv:128.0) Gecko/20100101 Firefox/128.0"
_nsfw_cache: dict = {}      # sub -> (state, expires_monotonic); state: True = исключить, False = можно, None = неизвестно
_nsfw_inflight: dict = {}   # sub -> future: одновременные элементы одного сабреддита ждут один запрос
_nsfw_sem: asyncio.Semaphore | None = None
_nsfw_pause_until = 0.0     # пауза всех запросов после 429


async def _nsfw_fetch(sub: str):
    """True = NSFW/закрытое сообщество, False = обычное, None = определить не удалось."""
    global _nsfw_sem, _nsfw_pause_until
    if _nsfw_sem is None:
        _nsfw_sem = asyncio.Semaphore(NSFW_CONCURRENCY)
    async with _nsfw_sem:
        try:
            async with _session.get(
                NSFW_ABOUT_URL.format(sub=sub),
                headers={"User-Agent": _NSFW_UA, "Accept": "application/json"},
                timeout=aiohttp.ClientTimeout(total=NSFW_TIMEOUT),
                proxy=NSFW_PROXY or None,
                allow_redirects=False,
            ) as resp:
                status = resp.status
                body = await resp.read()
                retry_after = resp.headers.get("Retry-After")
        except Exception:
            _stats["nsfw_lookup_errors"] += 1
            return None
    if status == 200:
        try:
            d = orjson.loads(body).get("data") or {}
        except Exception:
            return None
        if d.get("over18") or d.get("over_18") or d.get("quarantine") or d.get("subreddit_type") in ("private", "employees_only"):
            return True
        return False if ("over18" in d or "over_18" in d) else None
    if status in (403, 404):
        low = body[:300].lower()
        if b"private" in low or b"quarantin" in low or b"gated" in low or b"banned" in low:
            return True         # закрытые/карантинные сообщества тоже запрещены (hard rule 1)
        return None
    if status == 429:
        try:
            pause = min(300.0, float(retry_after)) if retry_after else 30.0
        except ValueError:
            pause = 30.0
        _nsfw_pause_until = time.monotonic() + pause
    _stats["nsfw_lookup_errors"] += 1
    return None


async def _nsfw_state(sub: str):
    now = time.monotonic()
    hit = _nsfw_cache.get(sub)
    if hit is not None and hit[1] > now:
        return hit[0]
    if now < _nsfw_pause_until:
        return None
    fut = _nsfw_inflight.get(sub)
    if fut is not None:
        return await fut
    fut = asyncio.get_running_loop().create_future()
    _nsfw_inflight[sub] = fut
    res = None
    try:
        _stats["nsfw_lookups"] += 1
        res = await _nsfw_fetch(sub)
    except Exception:
        res = None
    finally:
        _nsfw_inflight.pop(sub, None)
        if len(_nsfw_cache) >= NSFW_CACHE_MAX:
            _nsfw_cache.clear()
        _nsfw_cache[sub] = (res, now + (NSFW_CACHE_TTL if res is not None else NSFW_UNKNOWN_TTL))
        if not fut.done():
            fut.set_result(res)
    return res


# Сквозная трассировка задержки (выключена по умолчанию): TRACE_SAMPLE=N — пишем в лог "TRACE <этап> <external_id> <epoch>"
# для 1 из N элементов. Элемент выбирается по crc32(external_id), поэтому во всех сервисах трассируются одни и те же.
# Сводка: ./run.sh logs --no-color --since 10m ... | python3 tools/trace_latency.py
TRACE_SAMPLE = int(os.getenv("TRACE_SAMPLE", "0") or 0)


def _trace(stage: str, eid) -> None:
    if TRACE_SAMPLE and eid and zlib.crc32(str(eid).encode()) % TRACE_SAMPLE == 0:
        log.info(f"TRACE {stage} {eid} {time.time():.3f}")


async def _process_item(item) -> str:
    """Обёртка: считает исход обработки по доменам (domains.outcomes в /stats), чтобы видно было, на чём отсеивается домен."""
    try:
        outcome = await _process_item_impl(item)
    except Exception:
        try:
            _dom_outcome(item.get("domain", "") if isinstance(item, dict) else "", "exception")
        except Exception:
            pass
        raise
    try:
        _dom_outcome(item.get("domain", "") if isinstance(item, dict) else "", outcome)
    except Exception:
        pass
    return outcome


async def _process_item_impl(item) -> str:
    if not isinstance(item, dict) or not isinstance(item.get("content", ""), str):
        return "invalid_item"

    _stats["received"] += 1
    if TRACE_SAMPLE:
        _trace("c_in", item.get("external_id"))
    content = item.get("content", "")
    domain = item.get("domain", "")
    _dom_record(domain, "r")

    if NSFW_FILTER:
        for _k in _NSFW_FLAGS:
            _v = item.get(_k)
            if _v and (_v.strip().lower() in _TRUE if isinstance(_v, str) else True):   # строка "false"/"0" — не флаг
                _stats["filtered_nsfw"] += 1
                return "filtered_nsfw"

    raw_item = dict(item)
    item["author"] = _hash_author(item.get("author", ""))

    content, links_suffix = _split_links(content)
    item["content"] = content
    if links_suffix:
        item["links_suffix"] = links_suffix

    created_at_str = item.get("created_at", "")
    tweet_dt = _parse_created_at(created_at_str)
    if tweet_dt is None:
        _stats["filtered_time"] += 1
        if _stats["filtered_time"] % 20 == 1:
            log.warning(f"⚠️ created_at не распарсен, item отброшен: {created_at_str!r} (domain={domain})")
        return "invalid_created_at"
    age_seconds = (datetime.now(timezone.utc) - tweet_dt).total_seconds()
    if age_seconds > MAX_OLDNESS_SECONDS:
        _stats["filtered_old"] += 1
        return "filtered_old"
    if age_seconds < -MAX_FUTURE_SECONDS:
        _stats["filtered_time"] += 1
        if _stats["filtered_time"] % 20 == 1:
            log.warning(f"⚠️ created_at в будущем на {-age_seconds:.0f}с, item отброшен: {created_at_str!r} (domain={domain})")
        return "filtered_future"
    # exorde_data принимает ...SSZ[.fff]; threads.net шлёт +00:00
    item["created_at"] = _fmt_created_at(tweet_dt)

    ext_id = item.get("external_id", "")
    if ext_id:
        h = hash(ext_id)
        if h in _seen_ids:
            _stats["filtered_dup"] += 1
            return "duplicate"
        _seen_ids.add(h)
        _seen_order.append(h)
        if len(_seen_order) > _DEDUP_MAX_SIZE:
            for _ in range(_DEDUP_MAX_SIZE // 10):
                _seen_ids.discard(_seen_order.popleft())

    url = item.get("url")
    if URL_LOCAL_DEDUP and isinstance(url, str) and url:
        ts = _sent_urls.get(url)
        if ts is not None and time.time() - ts < URL_DEDUP_TTL:
            _stats["filtered_url_local"] += 1
            return "duplicate"

    if len(content) < MIN_TEXT_LEN:
        return "skipped_short"

    if NSFW_FILTER and NSFW_REDDIT_MODE == "check" and domain in ("reddit.com", "www.reddit.com"):
        _m = _REDDIT_SUB_RE.match(url) if isinstance(url, str) else None
        if _m:
            _st = await _nsfw_state(_m.group(1).lower())
            if _st:
                _stats["filtered_nsfw"] += 1
                return "filtered_nsfw"
            if _st is None:
                _stats["nsfw_unknown"] += 1
                if NSFW_UNKNOWN_ACTION == "drop":
                    return "nsfw_unknown"

    gpu_route = False
    if LANG_FILTER:
        if LANG_CLEAN_ON and _is_link_only(content):
            # только ссылки/media-маркеры, языка нет; на GPU такой текст бессмыслен
            _stats["lang_neutral"] += 1
            if LANG_NEUTRAL_ACTION != "pass":
                return "lang_neutral"
            lang, prob = LANG_FILTER, 1.0
        else:
            lang, prob = _detect_lang(content)
        if lang == LANG_FILTER:
            item["lang_ok"] = True
        elif LANG_FILTER == "en" and _looks_english(content):
            _stats["rescued_en"] += 1
            if _stats["rescued_en"] % 50 == 1:
                log.info(f"♻️ rescued en (langdetect={lang} p={prob:.2f}): {content[:100]!r}")
            item["lang_ok"] = True
        else:
            reason = None
            if lang is not None:
                _langs_seen[lang] += 1
                reason = _translate_block_reason(lang, prob, len(content))
                if (
                    reason == "low_confidence" and GPU_BACKEND and LOW_CONF_ROUTE
                    and len(content) <= TRANSLATE_MAX_CHARS and _tr_state["fill"] < TRANSLATE_BUSY_FILL
                ):
                    if prob < LOW_CONF_MIN_EFF or _norm_lang(lang) not in _tr_state["installed"]:
                        item["translate_route"] = "mul"
                    _stats["low_conf_routed"] += 1
                    reason = None
            if SHORT_FOREIGN_CHARS and lang is not None and reason is None and len(content) < SHORT_FOREIGN_CHARS:
                _stats["filtered_lang"] += 1
                _stats["filtered_short_foreign"] += 1
                return "filtered_lang"
            if lang is not None and reason is None:
                item["detected_lang"] = lang
                if GPU_BACKEND:
                    gpu_route = True
                else:
                    item["foreign_author"] = raw_item.get("author", "")
                    _stats["to_translate"] += 1
            elif lang is not None and not GPU_BACKEND and _gpu_route_ok(reason):
                item["detected_lang"] = lang
                gpu_route = True
            else:
                _stats["filtered_lang"] += 1
                if lang is not None:
                    _foreign_reasons[reason] += 1
                    _forward_foreign(raw_item)
                return "filtered_lang"

    if len(content) > MAX_TEXT_LEN:
        content = content[:MAX_TEXT_LEN]
        item["content"] = content
        _stats["truncated"] += 1

    if URL_DEDUP_MODE != "off" and isinstance(url, str) and url and _url_in_scope(domain):
        if URL_DEDUP_MODE == "enforce":
            if await _url_is_duplicate(url):
                _stats["filtered_url_dup"] += 1
                return "url_duplicate"
        else:
            _url_submit(url, False)

    if gpu_route:
        _trace("c_gpu", ext_id)
        _forward_gpu(item, raw_item)
        _dom_record(domain, "f")
        return "to_gpu"

    _trace("c_out", ext_id)
    if await forward_to_upipe(item):
        _stats["forwarded"] += 1
        if isinstance(url, str) and url:
            _lru_add(_sent_urls, url, time.time(), URL_DEDUP_CACHE_MAX)
        _dom_record(domain, "f")
        if _stats["forwarded"] % 50 == 0:
            log.info(
                f"📊 recv={_stats['received']} fwd={_stats['forwarded']} "
                f"old={_stats['filtered_old']} dup={_stats['filtered_dup']} lang={_stats['filtered_lang']} "
                f"rescued={_stats['rescued_en']} transl={_stats['to_translate']} gpu={_stats['to_gpu']} "
                f"lowconf={_stats['low_conf_routed']} foreign={_stats['foreign_sent']} dropped={_stats['dropped']}"
            )
        return "OK"

    _stats["errors"] += 1
    _stats["dropped"] += 1
    if _stats["dropped"] % 10 == 0:
        log.warning(f"⚠️  Потеряно элементов (upipe недоступен/503): {_stats['dropped']}")
    return "dropped"


_STATUS_BODIES: dict = {}


def _status_response(status: str) -> web.Response:
    """Ответ {"message": status} — байты кэшируются (статусов конечное число)."""
    body = _STATUS_BODIES.get(status)
    if body is None:
        body = _STATUS_BODIES[status] = json.dumps({"message": status}).encode("utf-8")
    return web.Response(body=body, content_type="application/json", charset="utf-8")


BATCH_CONCURRENCY = max(1, int(os.getenv("BATCH_CONCURRENCY", "128")))


async def _process_many(items: list) -> list:
    """Обработка пачки ограниченным числом воркеров вместо gather на весь массив."""
    if len(items) <= BATCH_CONCURRENCY:
        return await asyncio.gather(*(_process_item(i) for i in items))
    it = iter(items)
    out: list = []

    async def worker():
        for item in it:
            out.append(await _process_item(item))

    await asyncio.gather(*(worker() for _ in range(BATCH_CONCURRENCY)))
    return out


async def handle_store_item(request: web.Request) -> web.Response:
    try:
        item = orjson.loads(await request.read())
    except Exception as e:
        return web.json_response({"error": f"Invalid JSON: {e}"}, status=400)

    status = await _process_item(item)
    if status == "invalid_item":
        return web.json_response({"error": "expected JSON object with string 'content'"}, status=400)
    return _status_response("OK" if status == "dropped" else status)


async def handle_store_items(request: web.Request) -> web.Response:
    try:
        data = orjson.loads(await request.read())
    except Exception as e:
        return web.json_response({"error": f"Invalid JSON: {e}"}, status=400)

    if isinstance(data, dict) and isinstance(data.get("items"), list):
        data = data["items"]
    if not isinstance(data, list):
        return web.json_response({"error": "expected JSON array or {\"items\": [...]}"}, status=400)

    statuses = await _process_many(data)
    return web.json_response({
        "message": "OK",
        "count": len(data),
        "results": dict(Counter(statuses)),
    }, status=200)


async def handle_health(request: web.Request) -> web.Response:
    return web.json_response({
        "status": "ok",
        "stats": _stats,
        "url_dedup": _url_dedup_snapshot(),
        "upipe": UPIPE_URL,
        "lang_filter": LANG_FILTER or None,
        "translate": TRANSLATE,
        "gpu_translator": GPU_TRANSLATOR_URL or None,
        "gpu_translators": GPU_POOL.snapshot(),
        "foreign_forward_url": FOREIGN_FORWARD_URL or None,
    })


@web.middleware
async def cors_middleware(request: web.Request, handler):
    resp = await handler(request)
    resp.headers["Access-Control-Allow-Origin"] = "*"
    return resp


async def on_startup(app: web.Application):
    global _session
    connector = aiohttp.TCPConnector(limit=20, keepalive_timeout=60, ttl_dns_cache=300)
    _session = aiohttp.ClientSession(connector=connector)
    if TRANSLATE:
        app["poller"] = asyncio.create_task(_poll_translator())
    if GPU_POOL.enabled and not GPU_BACKEND:
        app["gpu_poller"] = asyncio.create_task(_poll_gpu_only())      # GPU как запасной путь при перегрузе CPU-переводчика
    if LANG_BACKEND != "fasttext":
        _ld_ready()     # прогрев на старте, чтобы первый запрос не ждал загрузки профилей
    global _url_evt
    _url_evt = asyncio.Event()
    if URL_DEDUP_MODE in ("shadow", "enforce"):
        app["url_workers"] = [asyncio.create_task(_url_worker()) for _ in range(URL_DEDUP_WORKERS)]
    log.info(f"🚀 Collector запущен на порту {COLLECTOR_PORT}")
    log.info(f"   Пересылает в upipe: {UPIPE_URL}")
    log.info(f"   Опрос очередей bpipe: {BPIPE_URLS}")
    log.info(
        f"   URL dedup: {URL_DEDUP_MODE} api={URL_DEDUP_API}{' via ' + URL_DEDUP_PROXY if URL_DEDUP_PROXY else ''} batch={URL_DEDUP_BATCH} "
        f"workers={URL_DEDUP_WORKERS} domains={URL_DEDUP_DOMAINS or 'all'}"
    )
    log.info(f"   Языковой фильтр: {LANG_FILTER or 'выключен'}")
    log.info(f"   TRANSLATE={TRANSLATE} backend={'gpu' if GPU_BACKEND else 'cpu'} translator={TRANSLATOR_URL if TRANSLATE else '-'}")
    log.info(f"   GPU translator: {GPU_TRANSLATOR_URL or 'выключен'} (причины: {sorted(GPU_ROUTE_REASONS)})")
    log.info(f"   low_confidence → перевод: {LOW_CONF_ROUTE} (порог языка {LOW_CONF_MIN_EFF}, ниже — mul)")
    log.info(f"   Детектор языка: {LANG_BACKEND} (порог уверенности {CONF_EFF})")
    log.info(f"   Не-{LANG_FILTER} без перевода → {FOREIGN_FORWARD_URL or 'выключено'}")
    log.info(f"   Макс. возраст твита: {MAX_OLDNESS_SECONDS}с ({MAX_OLDNESS_SECONDS/3600:.1f}ч)")
    log.info(f"   NSFW: filter={NSFW_FILTER} reddit={NSFW_REDDIT_MODE} unknown={NSFW_UNKNOWN_ACTION} proxy={NSFW_PROXY or '-'}")
    gc.collect()
    gc.freeze()     # всё, что создано при старте (модели, профили), больше не сканируется сборщиком


async def on_shutdown(app: web.Application):
    global _session
    for k in ("poller", "gpu_poller"):
        if k in app:
            app[k].cancel()
    for t in app.get("url_workers", []):
        t.cancel()
    if _session:
        await _session.close()
    log.info(f"📊 Итог: {_stats}")


app = web.Application(client_max_size=50 * 1024 * 1024, middlewares=[cors_middleware])
app.router.add_post("/store_item", handle_store_item)
app.router.add_post("/store_items", handle_store_items)
app.router.add_get("/queue", handle_queue)
app.router.add_get("/stats", handle_stats)
app.router.add_get("/health", handle_health)
app.on_startup.append(on_startup)
app.on_shutdown.append(on_shutdown)

if __name__ == "__main__":
    _loop = None
    if os.getenv("UVLOOP", "true").strip().lower() not in ("0", "false", "no", "off"):
        try:
            import uvloop
            _loop = uvloop.new_event_loop()     # uvloop.install() на Python 3.12 помечен устаревшим
        except ImportError:
            pass
    gc.set_threshold(int(os.getenv("GC_GEN0", "20000")), 20, 20)
    _access = os.getenv("ACCESS_LOG", "false").strip().lower() in ("1", "true", "yes", "on")
    web.run_app(app, host="0.0.0.0", port=COLLECTOR_PORT, print=None, loop=_loop,
                access_log=logging.getLogger("aiohttp.access") if _access else None)
