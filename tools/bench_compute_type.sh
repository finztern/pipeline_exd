#!/usr/bin/env bash
# Сравнение GPU_COMPUTE_TYPE float16 и int8_float16 на реальных образцах. На время теста translator_gpu ОСТАНАВЛИВАЕТСЯ
# (иностранные элементы не переводятся, английские идут как обычно) и ВСЕГДА запускается обратно, даже при ошибке или Ctrl+C.
#
#   Шаг 1 (один раз, ~10 минут): собрать реальные образцы. В .env добавить  GPU_SAMPLE_PATH=/models/samples.jsonl
#           и ./run.sh up -d --no-deps translator_gpu ; подождать, затем убрать строку из .env и снова up -d.
#   Шаг 2:  tools/bench_compute_type.sh                  (по умолчанию ct2_models/samples.jsonl)
#           tools/bench_compute_type.sh --quick -y       (короче; -y — без вопроса)
set -euo pipefail
cd "$(dirname "$0")/.."
SAMPLES="ct2_models/samples.jsonl"; ASSUME_YES=0; EXTRA=()
for a in "$@"; do
  case "$a" in
    -y) ASSUME_YES=1 ;;
    --samples=*) SAMPLES="${a#--samples=}" ;;
    *) EXTRA+=("$a") ;;
  esac
done
MOUNT=(); ARGS=()
if [ -f "$SAMPLES" ]; then
  echo "[bench] образцы: $SAMPLES ($(wc -l < "$SAMPLES") строк)"
  MOUNT=(-v "$(realpath "$SAMPLES"):/samples.jsonl:ro"); ARGS=(--samples /samples.jsonl)
else
  echo "[bench] ⚠ файл образцов '$SAMPLES' не найден — будет встроенный НЕрепрезентативный набор (см. шаг 1 в шапке скрипта)"
fi
if [ "$ASSUME_YES" -ne 1 ]; then
  read -r -p "translator_gpu будет остановлен на несколько минут. Продолжить? [y/N] " ans
  [ "$ans" = "y" ] || { echo "отмена"; exit 1; }
fi
mkdir -p bench_out
restore() { echo "[bench] возвращаю translator_gpu..."; ./run.sh up -d --no-deps translator_gpu; }
trap restore EXIT
./run.sh stop translator_gpu
./run.sh run --rm --no-deps -T -v "$PWD/tools:/tools:ro" -v "$PWD/bench_out:/out" "${MOUNT[@]}" \
  translator_gpu python /tools/bench_compute_type.py "${ARGS[@]}" "${EXTRA[@]}"
