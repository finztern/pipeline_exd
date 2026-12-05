#!/usr/bin/env python3
"""Сводка по логам bpipe: где уходит время в tag().

  ./run.sh logs --no-color --tail=3000 bpipe bpipe_2 2>&1 | python3 tools/tag_stats.py

Читает строки вида:  ⏱ tag n=20 total=0.41s | emb=0.05 emo=0.04 fdb=0.04 gdb=0.04 cpu_wait=0.00 build=0.05 clear=0.02 | ...
"""
import re
import sys
from collections import defaultdict

LINE = re.compile(r"⏱ tag n=(\d+) total=([\d.]+)s \| (.*?) \| classification_ms")
PAIR = re.compile(r"(\w+)=([\d.]+)")

n_lines = docs = 0
total = 0.0
stages: dict = defaultdict(float)
for line in sys.stdin:
    m = LINE.search(line)
    if not m:
        continue
    n_lines += 1
    docs += int(m.group(1))
    total += float(m.group(2))
    for k, v in PAIR.findall(m.group(3)):
        stages[k] += float(v)

if not n_lines:
    sys.exit("Строк '⏱ tag' не найдено: увеличьте --tail или проверьте, что bpipe обрабатывает батчи.")

print(f"батчей: {n_lines} | документов: {docs} | среднее на батч: {total / n_lines * 1000:.0f} мс "
      f"(~{docs / n_lines:.0f} док.) | на одну реплику: {docs / total:.0f} док/с, если она не простаивает\n")
print(f"{'стадия':<10}{'мс/батч':>10}{'доля':>8}")
for k, v in sorted(stages.items(), key=lambda kv: -kv[1]):
    print(f"{k:<10}{v / n_lines * 1000:>10.0f}{v / total * 100:>7.0f}%")
sh = {k: v / total * 100 for k, v in stages.items()}
print()
if sh.get("cpu_wait", 0) > 10:
    print("→ cpu_wait > 10%: критический путь — CPU-сентимент (VADER/finvader), а не GPU.")
if sh.get("clear", 0) > 5:
    print("→ clear > 5%: empty_cache() после каждого батча заметно дорог.")
if sh.get("build", 0) > 15:
    print("→ build > 15%: сборка результатов на CPU (Python) дороже, чем часть моделей.")
gpu = sum(sh.get(k, 0) for k in ("emb", "emo", "fdb", "gdb", "ttype", "irony", "cls"))
print(f"→ модели на GPU (emb+cls+emo+fdb+gdb): {gpu:.0f}% времени tag(); остальное — CPU и служебное.")
