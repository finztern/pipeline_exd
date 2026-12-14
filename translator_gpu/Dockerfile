FROM nvidia/cuda:12.2.2-cudnn8-runtime-ubuntu22.04

ENV DEBIAN_FRONTEND=noninteractive PYTHONUNBUFFERED=1

RUN apt-get update && apt-get install -y --no-install-recommends \
    python3 python3-pip curl ca-certificates \
    && rm -rf /var/lib/apt/lists/* \
    && ln -s /usr/bin/python3 /usr/bin/python

WORKDIR /app

# Установщик пакетов: pip (по умолчанию, как раньше) или uv (быстрее, параллельная загрузка). Включать осознанно:
#   ./run.sh build --build-arg INSTALLER=uv <сервис>
# Образ с PyTorch (индекс cu121/cpu + PyPI) собирался с историей конфликтов резолвера, поэтому uv здесь НЕ по умолчанию: для
# совпадения с pip выбор версий идёт по всем индексам сразу (--index-strategy unsafe-best-match), а сборку страхуют проверки ниже.
ARG INSTALLER=pip
ENV UV_LINK_MODE=copy UV_COMPILE_BYTECODE=1 UV_HTTP_TIMEOUT=300

RUN --mount=type=cache,target=/root/.cache/uv \
    if [ "$INSTALLER" = "uv" ]; then \
        pip3 install --no-cache-dir uv==0.13.10 && \
        INSTALL="uv pip install --system --index-strategy unsafe-best-match"; \
    else \
        INSTALL="pip3 install --no-cache-dir"; \
    fi && \
    $INSTALL \
    --index-url https://download.pytorch.org/whl/cpu \
    --extra-index-url https://pypi.org/simple \
    torch==2.5.1 \
    "numpy<2" \
    "transformers==4.46.3" \
    sentencepiece sacremoses \
    "ctranslate2==4.4.0" \
    "aiohttp>=3.9.0"

# Проверка на этапе сборки, что пакеты встали туда, откуда их импортирует интерпретатор (страховка для режима INSTALLER=uv)
RUN python3 -c "import torch, transformers, ctranslate2, aiohttp, sentencepiece; print('✅ зависимости переводчика импортируются, torch', torch.__version__)"

COPY translator_gpu.py tune.py ./

HEALTHCHECK --interval=15s --timeout=5s --retries=120 --start-period=120s \
    CMD curl -sf http://localhost:8004/health || exit 1

CMD ["python", "translator_gpu.py"]
