FROM python:3.12-slim

RUN apt-get update && apt-get install -y --no-install-recommends \
    curl ca-certificates \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1

# uv вместо pip: пакеты скачиваются и устанавливаются параллельно (на наборе upipe в ~6 раз быстрее pip, версии пакетов те же), а wheel'ы
# кешируются между сборками в BuildKit cache mount и в образ не попадают. uv ставится самим pip (никакого лишнего реестра образов).
# UV_COMPILE_BYTECODE=1: pip компилировал .pyc при установке, uv по умолчанию нет — без этого каждый старт контейнера
# компилировал бы импорты заново. UV_HTTP_TIMEOUT: большие wheel'ы (особенно за VPN) не должны падать по таймауту 30 с.
ENV UV_LINK_MODE=copy UV_COMPILE_BYTECODE=1 UV_HTTP_TIMEOUT=300
RUN pip install --no-cache-dir uv==0.13.10

RUN --mount=type=cache,target=/root/.cache/uv \
    uv pip install --system \
    "aiohttp>=3.9.0" \
    "orjson>=3.9.0" \
    "langdetect>=1.0.9" \
    "fast-langdetect>=1.2.0"

# uvloop необязателен: на платформах без готового колеса (например, 32-битный ARM) сервис работает на стандартном asyncio
RUN --mount=type=cache,target=/root/.cache/uv \
    uv pip install --system "uvloop>=0.19.0" || echo "uvloop недоступен, используется стандартный asyncio"

COPY lang_detect.py lang_ft.py gpu_pool.py collector.py .

HEALTHCHECK --interval=10s --timeout=5s --retries=3 \
    CMD curl -f http://localhost:9000/health || exit 1

CMD ["python", "collector.py"]
