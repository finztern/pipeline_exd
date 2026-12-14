FROM python:3.12-slim

RUN apt-get update && apt-get install -y --no-install-recommends \
    curl ca-certificates git \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# uv вместо pip: пакеты скачиваются и устанавливаются параллельно (на наборе upipe в ~6 раз быстрее pip, версии пакетов те же), а wheel'ы
# кешируются между сборками в BuildKit cache mount и в образ не попадают. uv ставится самим pip (никакого лишнего реестра образов).
# UV_COMPILE_BYTECODE=1: pip компилировал .pyc при установке, uv по умолчанию нет — без этого каждый старт контейнера
# компилировал бы импорты заново. UV_HTTP_TIMEOUT: большие wheel'ы (особенно за VPN) не должны падать по таймауту 30 с.
ENV UV_LINK_MODE=copy UV_COMPILE_BYTECODE=1 UV_HTTP_TIMEOUT=300
RUN pip install --no-cache-dir uv==0.13.10

RUN --mount=type=cache,target=/root/.cache/uv \
    uv pip install --system \
    "aiohttp>=3.9.0" \
    "aiohttp_socks>=0.8.0" \
    "orjson>=3.9.0" \
    "aioprometheus>=23.0.0"

# exorde_data без рекурсивных сабмодулей — см. комментарий в bpipe/Dockerfile
RUN --mount=type=cache,target=/root/.cache/uv \
    git clone --branch full --single-branch --no-recurse-submodules --depth 1 \
    https://github.com/exorde-labs/exorde_data.git /tmp/exorde_data \
    && uv pip install --system /tmp/exorde_data \
    && rm -rf /tmp/exorde_data

COPY transactioneer.py route_manager.py .

HEALTHCHECK --interval=15s --timeout=5s --retries=3 \
    CMD curl -f http://localhost:8002/health || exit 1

CMD ["python", "transactioneer.py"]
