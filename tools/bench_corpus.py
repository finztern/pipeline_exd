#!/usr/bin/env python3
"""Собирает корпус реальных текстов для bench_load.py из дампов транзакционера
(spool/sample.log, spool/classified.log, spool/rejected_probe.log).

Как набрать данные: в .env поставить SAMPLE_MAX=20000 (без SAMPLE_LANG и SAMPLE_DOMAIN), пересобрать транзакционер,
подождать, пока `queue.sample_left` в /stats дойдёт до 0, и вернуть SAMPLE_MAX=0.

Использование:
    python3 tools/bench_corpus.py spool/sample.log -o bench_corpus.jsonl
"""
import argparse
import collections
import json
import re
import sys

URL_ONLY = re.compile(r"^\s*(\[[^\]]*\]\s*,?\s*)?(--\s*)?https?://\S+\s*$")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("files", nargs="+")
    ap.add_argument("-o", "--out", default="bench_corpus.jsonl")
    ap.add_argument("--min-len", type=int, default=7, help="как MIN_TEXT_LEN в сборщике")
    args = ap.parse_args()

    seen, rows, langs, doms, skipped = set(), [], collections.Counter(), collections.Counter(), 0
    for path in args.files:
        for line in open(path, encoding="utf-8", errors="replace"):
            try:
                d = json.loads(line)
            except ValueError:
                continue
            item = d.get("item") if isinstance(d.get("item"), dict) else d
            text = (item.get("raw_content") or item.get("content") or "").strip()
            if len(text) < args.min_len or not any(c.isalpha() for c in text) or URL_ONLY.match(text) or text in seen:
                skipped += 1
                continue
            seen.add(text)
            lang = str(item.get("language") or "").lower()
            dom = item.get("domain") or "reddit.com"
            rows.append({"text": text, "lang": lang, "domain": dom})
            langs[lang] += 1
            doms[dom] += 1
    if not rows:
        sys.exit("в файлах не нашлось подходящих текстов")
    with open(args.out, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    en = langs.get("en", 0)
    print(f"записано {len(rows)} текстов в {args.out} (пропущено {skipped})")
    print(f"английских: {en} ({100 * en / len(rows):.0f}%), остальных: {len(rows) - en}")
    print("языки:", ", ".join(f"{k or '?'}={v}" for k, v in langs.most_common(12)))
    print("домены:", ", ".join(f"{k}={v}" for k, v in doms.most_common(8)))


if __name__ == "__main__":
    main()
