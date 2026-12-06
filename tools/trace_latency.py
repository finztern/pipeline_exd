#!/usr/bin/env python3
"""Сводка сквозной задержки по меткам TRACE из логов всех сервисов.

1) В .env:  TRACE_SAMPLE=20   (трассировать 1 из 20 элементов; 0 = выключено)  и  ./run.sh up -d  (пересоздаст сервисы)
2) Подождать 5-10 минут, затем:
   ./run.sh logs --no-color --since 10m collector upipe bpipe bpipe_2 transactioneer 2>&1 | python3 tools/trace_latency.py
3) Вернуть TRACE_SAMPLE=0.

Метки:  c_in (вход в collector) -> c_out | c_gpu (отдача в upipe | на GPU-перевод) -> u_in (приём upipe) -> u_get (взял воркер)
        -> u_out (отдача в bpipe) -> b_in (приём bpipe) -> b_proc (батч пошёл в ML) -> b_done (ML готов) -> b_out (отправка в
        transactioneer) -> t_in (приём transactioneer) -> t_done (загрузка в сеть Exorde завершена)
Все сервисы на одном хосте, часы общие, поэтому разности корректны.
"""
import re
import sys
from collections import defaultdict

ORDER = ["c_in", "c_gpu", "c_out", "u_in", "u_get", "u_out", "b_in", "b_proc", "b_done", "b_out", "t_in", "t_done"]
NAMES = {
    ("c_in", "c_out"): "collector: приём → отдача в upipe",
    ("c_in", "c_gpu"): "collector: приём → отдача на GPU-перевод",
    ("c_out", "u_in"): "сеть collector → upipe",
    ("c_gpu", "u_in"): "GPU-перевод + возврат в upipe",
    ("u_in", "u_get"): "очередь upipe",
    ("u_get", "u_out"): "обработка в upipe (язык, ключевые слова…)",
    ("u_out", "b_in"): "сеть upipe → bpipe",
    ("b_in", "b_proc"): "очередь bpipe + сбор батча",
    ("b_proc", "b_done"): "ML в bpipe (время всего батча)",
    ("b_done", "b_out"): "bpipe: подготовка отправки",
    ("b_out", "t_in"): "сеть bpipe → transactioneer",
    ("t_in", "t_done"): "валидация + выгрузка в сеть Exorde",
}
LINE = re.compile(r"TRACE (\w+) (\S+) ([\d.]+)")

items = defaultdict(dict)
for line in sys.stdin:
    m = LINE.search(line)
    if m and m.group(1) in ORDER:
        items[m.group(2)].setdefault(m.group(1), float(m.group(3)))

phases = defaultdict(list)
totals = []
done = failed = 0
for eid, st in items.items():
    present = [s for s in ORDER if s in st]
    for a, b in zip(present, present[1:]):
        d = (st[b] - st[a]) * 1000
        if d >= -50:                                   # допускаем небольшой разброс; явные несостыковки не учитываем
            phases[NAMES.get((a, b), f"{a} → {b}")].append(max(0.0, d))
    if "c_in" in st and "t_done" in st:
        totals.append((st["t_done"] - st["c_in"]) * 1000)
        done += 1
    elif "c_in" in st:
        failed += 1


def pct(v, p):
    v = sorted(v)
    return v[min(len(v) - 1, int(len(v) * p))]


if not items:
    sys.exit("Меток TRACE не найдено: проверьте TRACE_SAMPLE в .env, пересоздание сервисов и аргумент --since.")
print(f"элементов с метками: {len(items)} | дошли до выгрузки: {done} | не дошли (отброшены/в процессе/ошибка): {failed}\n")
print(f"{'этап':<46}{'n':>5}{'p50':>8}{'p90':>8}{'p99':>8}{'max':>8}   (мс)")
for key in [NAMES[k] for k in sorted(NAMES, key=lambda k: ORDER.index(k[0]))] + [k for k in phases if k not in NAMES.values()]:
    v = phases.get(key)
    if v:
        print(f"{key:<46}{len(v):>5}{pct(v, .5):>8.0f}{pct(v, .9):>8.0f}{pct(v, .99):>8.0f}{max(v):>8.0f}")
if totals:
    print(f"{'ИТОГО: вход в collector → выгрузка завершена':<46}{len(totals):>5}{pct(totals, .5):>8.0f}{pct(totals, .9):>8.0f}"
          f"{pct(totals, .99):>8.0f}{max(totals):>8.0f}")
    top = max(((k, pct(v, .5)) for k, v in phases.items()), key=lambda kv: kv[1])
    print(f"\n→ самый долгий этап по медиане: «{top[0]}» ({top[1]:.0f} мс)")
