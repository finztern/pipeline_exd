import asyncio
import logging
import os
import statistics
import time
from urllib.parse import quote, unquote, urlsplit

import uuid

from aiohttp import BasicAuth, ClientSession, ClientTimeout, TCPConnector
from aiohttp_socks import ProxyConnector

log = logging.getLogger("routes")

# VPN_MANAGED=true: узлы по подписке выбирает и держит контейнер vpn (vpn/manager.py), транзакционер ходит через его
# единый вход (socks5h://vpn:1080) и только через него: без прямого выхода и без собственных маршрутов по узлам.
VPN_MANAGED     = os.getenv("VPN_MANAGED", "false").lower() in ("1", "true", "yes")
MODE            = "vpn" if VPN_MANAGED else os.getenv("ROUTE_MODE", "auto").strip().lower()
ALLOW_DIRECT    = False if VPN_MANAGED else os.getenv("ROUTE_ALLOW_DIRECT", "true").lower() == "true"
VPN_FILE        = "" if VPN_MANAGED else os.getenv("ROUTE_VPN_FILE", "/data/vpn.txt")
PROXY_FILE      = os.getenv("ROUTE_PROXY_FILE", "/data/proxy.txt")
VLESS_URL       = "" if VPN_MANAGED else os.getenv("VLESS_URL", "").strip()
VPN_HOST        = os.getenv("ROUTE_VPN_HOST", "vpn")
VPN_BASE_PORT   = int(os.getenv("ROUTE_VPN_BASE_PORT", "10800"))
PROBE_INTERVAL  = float(os.getenv("ROUTE_PROBE_INTERVAL", "300"))
PROBE_SAMPLES   = max(1, int(os.getenv("ROUTE_PROBE_SAMPLES", "3")))
PROBE_TIMEOUT   = float(os.getenv("ROUTE_PROBE_TIMEOUT", "15"))
PROXY_MAX_MS    = float(os.getenv("ROUTE_PROXY_MAX_MS", "3000"))
PROBE_POST_BYTES = int(os.getenv("ROUTE_PROBE_POST_BYTES", "262144"))
MAIN_ADDRESS    = os.getenv("MAIN_ADDRESS", "")
SWITCH_MARGIN   = float(os.getenv("ROUTE_SWITCH_MARGIN", "0.85"))
FAIL_COOLDOWN   = float(os.getenv("ROUTE_FAIL_COOLDOWN", "60"))
FAIL_COOLDOWN_MAX = 1800.0
PROBE_PARALLEL  = max(1, int(os.getenv("ROUTE_PROBE_PARALLEL", "32")))
# Сколько VPN-маршрутов проверять за один цикл (сверх топа). Остальные проверяются по кругу.
# Без лимита при сотнях узлов один цикл занимал минуты и маршрут не выбирался.
PROBE_BATCH     = max(1, int(os.getenv("ROUTE_PROBE_BATCH", "60")))
PROBE_TOP       = max(1, int(os.getenv("ROUTE_PROBE_TOP", "10")))
MIN_PROBE_GAP   = 10.0
BAD_STATUS      = {403, 407, 451, 500, 502, 503, 504}
SOCKS_SCHEMES   = {"socks4", "socks5", "socks5h"}
VPN_SCHEMES     = ("vless://", "hysteria2://", "hy2://")
HUB_SOCKS       = [x.strip() for x in os.getenv("HUB_SOCKS_URL", "").split(",") if x.strip()]
if VPN_MANAGED and not HUB_SOCKS:
    HUB_SOCKS = ["socks5h://vpn:1080"]


def _read_lines(path: str) -> list:
    try:
        with open(path, encoding="utf-8") as f:
            return [l.strip() for l in f.read().splitlines() if l.strip() and not l.strip().startswith("#")]
    except OSError:
        return []


def _vpn_links() -> list:
    links = [l for l in _read_lines(VPN_FILE) if l.startswith(VPN_SCHEMES)]
    if not links and VLESS_URL.startswith(VPN_SCHEMES):
        links = [VLESS_URL]
    return links


def _parse_proxy(line: str) -> list:
    if "://" in line:
        scheme, rest = line.split("://", 1)
        scheme = scheme.lower()
        schemes = [{"socks": "socks5"}.get(scheme, scheme)]
    else:
        rest, schemes = line, ["http", "socks5"]
    u = urlsplit("//" + rest.rstrip("/"))
    try:
        host, port = u.hostname, u.port
    except ValueError:
        return []
    if not host or not port:
        return []
    user, pwd = unquote(u.username or ""), unquote(u.password or "")
    return [(s, host, port, user, pwd) for s in schemes if s == "http" or s in SOCKS_SCHEMES]


def multipart_file(filename: str, content) -> tuple:
    """content: str или bytes (orjson.dumps отдаёт bytes — лишнего encode/decode нет)."""
    b = uuid.uuid4().hex
    head = (f'--{b}\r\nContent-Disposition: form-data; name="file"; filename="{filename}"\r\n'
            f'Content-Type: application/json\r\n\r\n').encode()
    body = content if isinstance(content, (bytes, bytearray)) else content.encode("utf-8")
    return head + body + f"\r\n--{b}--\r\n".encode(), f"multipart/form-data; boundary={b}"


def is_mangled(status: int, body: str) -> bool:
    return status == 400 and "multipart" in body.lower()


class Route:
    def __init__(self, name, kind, scheme="", host="", port=0, user="", pwd=""):
        self.name, self.kind, self.scheme = name, kind, scheme
        self.host, self.port, self.user, self.pwd = host, port, user, pwd
        self.ok = False
        self.probed_mono = 0.0
        self.latency = None
        self.error = "не проверен"
        self.fail_until = 0.0
        self.fail_streak = 0
        self.uploads = 0
        self.failures = 0
        self._session = None

    def _session_get(self) -> ClientSession:
        if self._session is None or self._session.closed:
            if self.scheme in SOCKS_SCHEMES:
                auth = f"{quote(self.user, safe='')}:{quote(self.pwd, safe='')}@" if self.user else ""
                conn = ProxyConnector.from_url(
                    f"{self.scheme}://{auth}{self.host}:{self.port}", rdns=True, keepalive_timeout=30,
                )
            else:
                conn = TCPConnector(keepalive_timeout=30)
            self._session = ClientSession(connector=conn)
        return self._session

    def request(self, method: str, url: str, **kw):
        if self.scheme == "http":
            kw["proxy"] = f"http://{self.host}:{self.port}"
            if self.user:
                kw["proxy_auth"] = BasicAuth(self.user, self.pwd)
        return self._session_get().request(method, url, **kw)

    async def close(self):
        if self._session and not self._session.closed:
            await self._session.close()


class RouteManager:
    def __init__(self, upload_url: str):
        u = urlsplit(upload_url)
        self.upload_url = upload_url
        self.probe_url = os.getenv("ROUTE_PROBE_URL", "").strip() or f"{u.scheme}://{u.netloc}/"
        self.routes = self._build()
        self.current = None
        self.probed_at = 0.0
        self._wake = asyncio.Event()
        self._ready = asyncio.Event()

    def _build(self) -> list:
        routes = []
        if MODE in ("auto", "vpn"):
            for i, link in enumerate(_vpn_links()):
                u = urlsplit(link)
                remark = unquote(u.fragment) or u.hostname or ""
                proto = "hy2" if u.scheme in ("hysteria2", "hy2") else "vless"
                routes.append(Route(f"vpn-{i}:{proto}:{remark}", "vpn", "socks5", VPN_HOST, VPN_BASE_PORT + i))
        if MODE in ("auto", "vpn"):
            for url in HUB_SOCKS:
                for scheme, host, port, user, pwd in _parse_proxy(url):
                    if scheme in SOCKS_SCHEMES:
                        routes.append(Route(f"hub:{host}:{port}", "vpn", scheme, host, port, user, pwd))
        if MODE == "direct" or (MODE == "auto" and ALLOW_DIRECT):
            routes.append(Route("direct", "direct"))
        if MODE in ("auto", "proxy"):
            for line in _read_lines(PROXY_FILE):
                for scheme, host, port, user, pwd in _parse_proxy(line):
                    routes.append(Route(f"proxy:{host}:{port}/{scheme}", "proxy", scheme, host, port, user, pwd))
        return routes

    def _usable(self, r: Route) -> bool:
        if not r.ok or r.fail_until > time.monotonic():
            return False
        return r.kind != "proxy" or r.latency <= PROXY_MAX_MS

    async def _probe_one(self, r: Route, sem: asyncio.Semaphore):
        async with sem:
            times, err = [], ""
            samples = PROBE_SAMPLES if r.ok else 1
            for _ in range(samples):
                t0 = time.perf_counter()
                try:
                    if PROBE_POST_BYTES > 0:
                        payload, ctype = multipart_file(
                            "probe.json", '{"items":[],"kind":"SPOTTING","pad":"' + "x" * PROBE_POST_BYTES + '"}',
                        )
                        req = r.request("POST", self.upload_url, data=payload,
                                        headers={"MAIN_ADDRESS": MAIN_ADDRESS, "Content-Type": ctype},
                                        timeout=ClientTimeout(total=PROBE_TIMEOUT))
                    else:
                        req = r.request("HEAD", self.probe_url, timeout=ClientTimeout(total=PROBE_TIMEOUT),
                                        allow_redirects=False)
                    async with req as resp:
                        text = (await resp.read()).decode("utf-8", "replace")
                        status = resp.status
                except Exception as e:
                    err = f"{type(e).__name__}: {e}"[:120]
                    break
                if status in BAD_STATUS:
                    err = f"HTTP {status}"
                    break
                if PROBE_POST_BYTES > 0 and is_mangled(status, text):
                    err = "прокси ломает multipart"
                    break
                times.append((time.perf_counter() - t0) * 1000)
            r.ok = bool(times) and not err
            r.latency = statistics.median(times) if r.ok else None
            r.error = "" if r.ok else (err or "нет ответов")
            r.probed_mono = time.monotonic()
            if r.ok and self.current is None:
                self._choose()  # не ждём конца цикла: первый рабочий маршрут сразу в дело

    def _probe_targets(self) -> list:
        """Не-VPN маршруты проверяем всегда; из VPN: топ рабочих + текущий + самые давно не проверявшиеся."""
        vpn = [r for r in self.routes if r.kind == "vpn"]
        if len(vpn) <= PROBE_TOP + PROBE_BATCH:
            return list(self.routes)
        top = sorted((r for r in vpn if r.ok and r.latency is not None), key=lambda r: r.latency)[:PROBE_TOP]
        chosen = {id(r) for r in top}
        if self.current is not None and self.current.kind == "vpn":
            chosen.add(id(self.current))
        rest = sorted((r for r in vpn if id(r) not in chosen), key=lambda r: r.probed_mono)[:PROBE_BATCH]
        chosen.update(id(r) for r in rest)
        return [r for r in self.routes if r.kind != "vpn" or id(r) in chosen]

    async def probe_all(self):
        sem = asyncio.Semaphore(PROBE_PARALLEL)
        targets = self._probe_targets()
        await asyncio.gather(*(self._probe_one(r, sem) for r in targets))
        self.probed_at = time.time()
        self._choose()
        ok = sorted((r for r in self.routes if r.ok), key=lambda r: r.latency)
        log.info(
            f"🛣 проверено {len(targets)} из {len(self.routes)} маршрутов, рабочих {len(ok)}: "
            + " | ".join(f"{r.name}={r.latency:.0f}ms" for r in ok[:10])
            + f" → активный: {self.active_name()}"
        )

    def _choose(self):
        good = sorted((r for r in self.routes if self._usable(r)), key=lambda r: r.latency)
        if not good:
            if self.current is not None:
                log.error("❌ ни один маршрут не прошёл проверку")
            self.current = None
            return
        best = good[0]
        cur = self.current
        self._ready.set()
        if cur in good and best is not cur and best.latency >= cur.latency * SWITCH_MARGIN:
            best = cur
        if best is not cur:
            log.info(f"🔀 маршрут: {cur.name if cur else '-'} → {best.name} ({best.latency:.0f}ms)")
        self.current = best

    def pick(self):
        now = time.monotonic()
        if self.current and self.current.fail_until <= now:
            return self.current
        live = [r for r in self.routes if r.fail_until <= now]
        good = sorted((r for r in live if self._usable(r)), key=lambda r: r.latency)
        if good:
            return good[0]
        pool = live or self.routes
        return min(pool, key=lambda r: (r.kind == "proxy", r.fail_until), default=None)

    def report_success(self, r: Route):
        r.uploads += 1
        r.fail_streak = 0

    def report_failure(self, r: Route):
        r.failures += 1
        r.fail_streak += 1
        r.fail_until = time.monotonic() + min(FAIL_COOLDOWN * 2 ** (r.fail_streak - 1), FAIL_COOLDOWN_MAX)
        log.warning(f"⚠️ маршрут {r.name}: сбой #{r.fail_streak}, пауза до повторного использования")
        if self.current is r:
            self.current = None
        self._wake.set()

    async def wait_ready(self, timeout: float) -> bool:
        try:
            await asyncio.wait_for(self._ready.wait(), timeout)
            return True
        except asyncio.TimeoutError:
            return False

    async def run(self):
        first = True
        while True:
            if not first:
                # пока нет рабочего маршрута, не ждём полный интервал
                wait = MIN_PROBE_GAP if self.current is None else PROBE_INTERVAL
                try:
                    await asyncio.wait_for(self._wake.wait(), wait)
                except asyncio.TimeoutError:
                    pass
            first = False
            self._wake.clear()
            try:
                await self.probe_all()
            except Exception as e:
                log.error(f"probe error: {e}", exc_info=True)
            await asyncio.sleep(MIN_PROBE_GAP)

    def active_name(self) -> str:
        r = self.current
        return r.name if r else "-"

    def snapshot(self) -> dict:
        now = time.monotonic()
        return {
            "mode": MODE,
            "active": self.active_name(),
            "probe_url": self.upload_url if PROBE_POST_BYTES > 0 else self.probe_url,
            "probe_post_bytes": PROBE_POST_BYTES,
            "probed_at": int(self.probed_at),
            "proxy_max_ms": PROXY_MAX_MS,
            "routes": [
                {
                    "name": r.name,
                    "kind": r.kind,
                    "ok": r.ok,
                    "latency_ms": round(r.latency, 1) if r.latency is not None else None,
                    "error": r.error,
                    "cooldown_s": max(0, int(r.fail_until - now)),
                    "uploads": r.uploads,
                    "failures": r.failures,
                    "active": r is self.current,
                }
                for r in sorted(self.routes, key=lambda r: (not r.ok, r.latency or 1e9))
            ],
        }

    async def close(self):
        await asyncio.gather(*(r.close() for r in self.routes), return_exceptions=True)
