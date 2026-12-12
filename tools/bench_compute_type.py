#!/usr/bin/env python3
"""Сравнение GPU_COMPUTE_TYPE (float16 против int8_float16) на ваших данных.

Запускается ВНУТРИ образа translator_gpu (через tools/bench_compute_type.sh): грузит те же модели тем же кодом, что и боевой
переводчик, и для каждого типа измеряет скорость (по размерам батча), занимаемую видеопамять и сравнивает сами переводы.
Порядок прогонов A-B-A (float16, int8_float16, float16), чтобы отличить эффект типа от дрейфа (нагрев GPU, фон).

Корпус: JSONL из GPU_SAMPLE_PATH ({"detected_lang": "ko", "content": "..."}); без него берётся небольшой встроенный набор
(он НЕ репрезентативен: для честного вывода соберите образцы с боевого потока, см. tools/bench_compute_type.sh).
"""
import argparse
import difflib
import gc
import json
import os
import statistics
import subprocess
import sys
import time
from collections import Counter

DEFAULT_COMPUTES = ("float16", "int8_float16", "float16")

SYNTH = [
    ("ko", "네 선생님 평온한 한 주 보내시길 바랄게요"), ("ko", "굿모닝 감정을 잘 다스리고 무탈한 한 주 보내길"),
    ("ko", "샘플 필요하시면 방판이요 문의주세요"), ("ko", "오늘도 그냥하자 힘내요 우리"), ("ko", "당연히 댕겨왔쥬 내 치아도 부탁해"),
    ("ko", "결혼 축하해 나는 청첩장 모바일청첩장 하는데 구경와"), ("ko", "헉 이런 정보도 너무 필요해 저장해둘게"),
    ("id", "Iya kak kaget banget soalnya gada hujan"), ("id", "Terima kasih banyak atas bantuannya semalam"),
    ("id", "Besok ada acara apa di kantor kita ya"), ("id", "Harga barang sekarang naik terus ya"),
    ("ja", "今日はとても良い天気ですね、散歩に行きましょう"), ("ja", "新しい設定を共有します、感想を教えてください"),
    ("ru", "Не пойму а чё вы обижаетесь, не в курсе за что вводят санкции"), ("ru", "Учите английский, что сказать"),
    ("ru", "Завтра будет дождь, возьмите зонт"), ("es", "Mi nueva configuración de escritorio después de muchos meses"),
    ("es", "Amén y amén, que Dios los bendiga a todos"), ("pt", "Aceito sim, obrigado pela oferta de ontem"),
    ("pt", "Boa noite pessoal, até amanhã"), ("de", "Das ist wirklich ein sehr schöner Blickwinkel, danke fürs Teilen"),
    ("tr", "Bugün hava çok güzel, parka gidelim mi"), ("vi", "Hôm nay trời đẹp quá, đi dạo thôi"),
    ("zh", "今天天气真好，我们一起去公园吧"), ("zh", "这个设置真不错，谢谢分享"), ("it", "Buonanotte a tutti, a domani"),
    ("fr", "Merci beaucoup pour votre aide hier soir"), ("ar", "شكرا جزيلا على مساعدتكم أمس"), ("th", "วันนี้อากาศดีมาก ไปเดินเล่นกันเถอะ"),
    ("pl", "Dziękuję bardzo za wczorajszą pomoc"), ("hi", "आज मौसम बहुत अच्छा है, चलो टहलने चलते हैं"), ("tl", "Salamat po sa tulong ninyo kagabi"),
]


def vram_mib():
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
                             capture_output=True, text=True, timeout=10).stdout.strip().splitlines()
        return int(out[0])
    except Exception:
        return None


def pct(values, p):
    if not values:
        return 0.0
    v = sorted(values)
    return v[min(len(v) - 1, int(len(v) * p))]


def load_corpus(path):
    if path and os.path.isfile(path):
        items = []
        with open(path, encoding="utf-8") as f:
            for line in f:
                try:
                    d = json.loads(line)
                    items.append((str(d.get("detected_lang", "")).lower(), str(d.get("content", ""))))
                except Exception:
                    continue
        return items, True
    return list(SYNTH) * 12, False


def pick_groups(tg, corpus, top_models, per_model, min_items):
    groups, skipped, seen = {}, Counter(), set()
    for lang, text in corpus:
        t = tg._clean(text) if getattr(tg, "STRIP_EMOJI", False) else text
        if not any(ch.isalnum() for ch in t) or (lang, t) in seen:
            continue
        seen.add((lang, t))
        chosen = None
        for name, nllb, code in tg._candidates(lang):
            if os.path.isfile(os.path.join(tg.MODELS_DIR, name.replace("/", "__"), "model.bin")):
                chosen = (name, nllb, code)
                break
        if not chosen:
            skipped[lang] += 1
            continue
        g = groups.setdefault(chosen[0], {"nllb": chosen[1], "texts": [], "srcs": [], "langs": []})
        if len(g["texts"]) < per_model:
            g["texts"].append(t)
            g["srcs"].append(chosen[2])
            g["langs"].append(lang)
    groups = {k: v for k, v in groups.items() if len(v["texts"]) >= min_items}
    top = sorted(groups, key=lambda k: -len(groups[k]["texts"]))[:top_models]
    return {k: groups[k] for k in top}, skipped


def run_compute(compute, groups, make_backend, batch_sizes, max_calls, quality_bs):
    base = vram_mib()
    t0 = time.perf_counter()
    backends = {name: make_backend(name, g["nllb"], compute) for name, g in groups.items()}
    load_s = time.perf_counter() - t0
    used = (vram_mib() - base) if base is not None and vram_mib() is not None else None
    timings = {bs: {"calls": [], "items": 0, "time": 0.0} for bs in batch_sizes}
    outs = {}
    for name, g in groups.items():
        be, texts, srcs = backends[name], g["texts"], g["srcs"]
        be.translate(texts[:4], srcs[:4])                                   # прогрев
        for bs in batch_sizes:
            starts = list(range(0, len(texts), bs))
            if len(starts) > max_calls:
                step = len(starts) / max_calls
                starts = [starts[int(i * step)] for i in range(max_calls)]
            for s in starts:
                a, b = texts[s:s + bs], srcs[s:s + bs]
                t1 = time.perf_counter()
                be.translate(a, b)
                dt = time.perf_counter() - t1
                tm = timings[bs]
                tm["calls"].append(dt * 1000)
                tm["items"] += len(a)
                tm["time"] += dt
        res = []
        for s in range(0, len(texts), quality_bs):
            res.extend(be.translate(texts[s:s + quality_bs], srcs[s:s + quality_bs]))
        outs[name] = res
    for be in backends.values():
        try:
            be.tr.unload_model()
        except Exception:
            pass
    del backends
    gc.collect()
    time.sleep(1.0)
    return {"compute": compute, "load_s": load_s, "vram_mib": used, "timings": timings, "outs": outs}


def compare_outputs(tg, groups, outs_a, outs_b, examples=15):
    capped = getattr(tg, "_CAPPED", "\x00capped\x00")
    n = eq = 0
    sims, per_lang, worst = [], {}, []
    flags = Counter()
    for name, g in groups.items():
        for i, (a, b) in enumerate(zip(outs_a[name], outs_b[name])):
            n += 1
            a_s, b_s = ("" if a is None else a), ("" if b is None else b)
            for tag, v in (("A", a_s), ("B", b_s)):
                flags[tag + "_capped"] += v == capped
                flags[tag + "_empty"] += v == ""
                flags[tag + "_same_as_src"] += v == g["texts"][i]
            if a_s == b_s:
                eq += 1
                sim = 1.0
            else:
                sim = difflib.SequenceMatcher(None, a_s[:400], b_s[:400]).ratio()
                worst.append((sim, g["langs"][i], g["texts"][i][:120], a_s[:160], b_s[:160]))
            sims.append(sim)
            pl = per_lang.setdefault(g["langs"][i], [0, 0, 0.0])
            pl[0] += 1
            pl[1] += a_s == b_s
            pl[2] += sim
    worst.sort(key=lambda x: x[0])
    return {
        "items": n, "exact_pct": 100.0 * eq / max(1, n), "similarity": statistics.fmean(sims) if sims else 1.0,
        "flags": dict(flags), "worst": worst[:examples],
        "per_lang": {k: {"items": v[0], "exact_pct": 100.0 * v[1] / v[0], "similarity": v[2] / v[0]} for k, v in per_lang.items()},
    }


def speed_table(run, batch_sizes):
    out = {}
    for bs in batch_sizes:
        t = run["timings"][bs]
        out[bs] = {"p50_ms": pct(t["calls"], .5), "p90_ms": pct(t["calls"], .9),
                   "items_s": t["items"] / t["time"] if t["time"] else 0.0, "calls": len(t["calls"])}
    return out


def build_report(tg, groups, runs, batch_sizes):
    a1, b, a2 = runs
    sa1, sb, sa2 = (speed_table(r, batch_sizes) for r in (a1, b, a2))
    rep = {"models": {k: len(v["texts"]) for k, v in groups.items()}, "batch_sizes": list(batch_sizes), "speed": {}, "vram_mib": {},
           "load_s": {}, "drift_pct": {}}
    for bs in batch_sizes:
        fa = (sa1[bs]["items_s"] + sa2[bs]["items_s"]) / 2
        rep["speed"][bs] = {"A_items_s": fa, "B_items_s": sb[bs]["items_s"], "ratio": sb[bs]["items_s"] / fa if fa else 0.0,
                            "A_p50_ms": (sa1[bs]["p50_ms"] + sa2[bs]["p50_ms"]) / 2, "B_p50_ms": sb[bs]["p50_ms"],
                            "A_p90_ms": (sa1[bs]["p90_ms"] + sa2[bs]["p90_ms"]) / 2, "B_p90_ms": sb[bs]["p90_ms"]}
        rep["drift_pct"][bs] = 100.0 * abs(sa1[bs]["items_s"] - sa2[bs]["items_s"]) / max(1e-9, (sa1[bs]["items_s"] + sa2[bs]["items_s"]) / 2)
    rep["vram_mib"] = {"A": a1["vram_mib"], "B": b["vram_mib"]}
    rep["load_s"] = {"A": a1["load_s"], "B": b["load_s"]}
    rep["quality_AB"] = compare_outputs(tg, groups, a1["outs"], b["outs"])
    rep["quality_AA"] = compare_outputs(tg, groups, a1["outs"], a2["outs"], examples=0)     # контроль: float16 сам с собой
    return rep


def verdict(rep):
    lines = []
    ratios = [v["ratio"] for v in rep["speed"].values()]
    worst, best = min(ratios), max(ratios)
    drift = max(rep["drift_pct"].values())
    if worst < 0.90:
        lines.append(f"СКОРОСТЬ: int8_float16 МЕДЛЕННЕЕ (до {100 * (1 - worst):.0f}% по одному из размеров батча) — не включать.")
    elif best > 1.10 and worst >= 0.95:
        lines.append(f"СКОРОСТЬ: int8_float16 быстрее (до +{100 * (best - 1):.0f}%).")
    else:
        lines.append(f"СКОРОСТЬ: без заметной разницы (от {worst:.2f}× до {best:.2f}× относительно float16).")
    if drift > 8:
        lines.append(f"  ⚠ дрейф между двумя прогонами float16 {drift:.0f}% — результат шумный, повторите в спокойное время.")
    va, vb = rep["vram_mib"]["A"], rep["vram_mib"]["B"]
    if va and vb:
        lines.append(f"ПАМЯТЬ: float16 {va} МиБ -> int8_float16 {vb} МиБ ({100 * (vb - va) / va:+.0f}%), экономия {va - vb} МиБ на {len(rep['models'])} моделях.")
    q = rep["quality_AB"]
    if q["exact_pct"] >= 97 and q["similarity"] >= 0.99:
        lines.append(f"КАЧЕСТВО: практически идентично (совпадает {q['exact_pct']:.1f}% переводов, схожесть {q['similarity']:.3f}).")
    else:
        lines.append(f"КАЧЕСТВО: заметные отличия (совпадает {q['exact_pct']:.1f}%, схожесть {q['similarity']:.3f}) — посмотрите примеры в diff_examples.txt.")
    fa, fb = q["flags"], q["flags"]
    lines.append(f"  зациклено: float16 {fa.get('A_capped', 0)} / int8_float16 {fb.get('B_capped', 0)}; пусто: {fa.get('A_empty', 0)} / {fb.get('B_empty', 0)}; "
                 f"совпало с оригиналом: {fa.get('A_same_as_src', 0)} / {fb.get('B_same_as_src', 0)}")
    return lines


def print_report(rep, real_corpus):
    print("\n================ РЕЗУЛЬТАТ ================")
    if not real_corpus:
        print("⚠ встроенный корпус (не репрезентативен); для честного вывода соберите образцы с боевого потока")
    print("модели и число текстов:", rep["models"])
    print(f"\n{'батч':>5} | {'float16 мс p50/p90':>20} {'эл/с':>8} | {'int8_float16 мс p50/p90':>24} {'эл/с':>8} | {'отношение':>9}")
    for bs, v in rep["speed"].items():
        print(f"{bs:>5} | {v['A_p50_ms']:>9.0f}/{v['A_p90_ms']:<9.0f} {v['A_items_s']:>8.1f} | {v['B_p50_ms']:>11.0f}/{v['B_p90_ms']:<11.0f} {v['B_items_s']:>8.1f} | {v['ratio']:>8.2f}×")
    print(f"\nдрейф float16 между прогонами: " + ", ".join(f"bs{bs}: {d:.0f}%" for bs, d in rep["drift_pct"].items()))
    print(f"загрузка моделей: float16 {rep['load_s']['A']:.0f}с, int8_float16 {rep['load_s']['B']:.0f}с")
    qa = rep["quality_AA"]
    print(f"контроль воспроизводимости (float16 против float16): совпадает {qa['exact_pct']:.1f}%")
    print("\n" + "\n".join(verdict(rep)))
    pl = sorted(rep["quality_AB"]["per_lang"].items(), key=lambda kv: kv[1]["exact_pct"])[:6]
    print("языки с наибольшими отличиями:", ", ".join(f"{k} {v['exact_pct']:.0f}% ({v['items']})" for k, v in pl))


def main(argv=None, tg=None, make_backend=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--samples", default=os.getenv("BENCH_SAMPLES", ""))
    ap.add_argument("--out", default="/out")
    ap.add_argument("--models", type=int, default=8, help="сколько самых частых моделей тестировать")
    ap.add_argument("--per-model", type=int, default=300)
    ap.add_argument("--min-items", type=int, default=12)
    ap.add_argument("--batch-sizes", default="1,4,16,32")
    ap.add_argument("--max-calls", type=int, default=25, help="вызовов на модель и размер батча")
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--computes", default=",".join(DEFAULT_COMPUTES))
    args = ap.parse_args(argv)
    if args.quick:
        args.models, args.max_calls, args.per_model = min(args.models, 5), 10, 120
    if not (args.samples and os.path.isfile(args.samples)):
        args.min_items = min(args.min_items, 3)                      # во встроенном наборе мало текстов на язык
    sizes = [int(x) for x in args.batch_sizes.split(",")]
    computes = args.computes.split(",")
    if tg is None:
        sys.path.insert(0, os.environ.get("TG_PATH", "/app"))
        import translator_gpu as tg                                    # noqa: E402  тот же код, что в боевом сервисе
        import ctranslate2
        sup = ctranslate2.get_supported_compute_types(tg.DEVICE)
        for c in set(computes):
            if c not in sup:
                sys.exit(f"Тип {c} не поддерживается на этом устройстве: {sorted(sup)}")

        def make_backend(name, nllb, compute):
            tg.COMPUTE = compute                                       # Backend читает глобальную COMPUTE при создании
            return tg.Backend(name, nllb, compute)
    corpus, real = load_corpus(args.samples)
    groups, skipped = pick_groups(tg, corpus, args.models, args.per_model, args.min_items)
    if not groups:
        sys.exit("Нет готовых моделей под корпус (модели должны быть уже сконвертированы в /models). "
                 f"Пропущено языков: {dict(skipped)}")
    print(f"корпус: {len(corpus)} текстов ({'реальные образцы' if real else 'встроенный набор'}); моделей в тесте: {len(groups)}; "
          f"пропущено (нет модели): {sum(skipped.values())}")
    runs = []
    for c in computes:
        print(f"\n→ прогон {c} …", flush=True)
        runs.append(run_compute(c, groups, make_backend, sizes, args.max_calls, quality_bs=16))
        sp = speed_table(runs[-1], sizes)
        print("   " + "; ".join(f"bs{bs}: {v['items_s']:.1f} эл/с" for bs, v in sp.items()) + f"; VRAM +{runs[-1]['vram_mib']} МиБ")
    rep = build_report(tg, groups, runs, sizes)
    print_report(rep, real)
    try:
        os.makedirs(args.out, exist_ok=True)
        with open(os.path.join(args.out, "report.json"), "w", encoding="utf-8") as f:
            json.dump({k: v for k, v in rep.items() if k != "quality_AB"} | {"quality_AB": {k: v for k, v in rep["quality_AB"].items() if k != "worst"}},
                      f, ensure_ascii=False, indent=1, default=str)
        with open(os.path.join(args.out, "diff_examples.txt"), "w", encoding="utf-8") as f:
            for sim, lang, src, a, b in rep["quality_AB"]["worst"]:
                f.write(f"[{lang}] схожесть {sim:.2f}\n  исходник : {src}\n  float16  : {a}\n  int8_f16 : {b}\n\n")
        print(f"\nотчёт: {args.out}/report.json, примеры отличий: {args.out}/diff_examples.txt")
    except OSError as e:
        print(f"(не удалось записать отчёт: {e})")
    return rep


if __name__ == "__main__":
    main()
