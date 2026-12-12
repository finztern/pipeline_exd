"""Проверка логики bench_compute_type.py без GPU: python3 tools/test_bench_compute_type.py"""
import os, sys, tempfile, time, types
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import bench_compute_type as B

tmp = tempfile.mkdtemp()
for l in ("ko", "id", "ja", "ru", "es", "de", "tr", "vi", "zh", "pt", "it", "fr", "ar", "th", "pl", "hi", "tl"):
    d = os.path.join(tmp, f"Helsinki-NLP__opus-mt-{l}-en"); os.makedirs(d); open(os.path.join(d, "model.bin"), "w").close()
tg = types.SimpleNamespace(STRIP_EMOJI=True, MODELS_DIR=tmp, _CAPPED="\x00capped\x00",
                           _clean=lambda t: " ".join(t.replace("😊", " ").split()),
                           _candidates=lambda lang: [(f"Helsinki-NLP/opus-mt-{lang}-en", False, "")])


class Fake:
    def __init__(self, compute):
        self.compute, self.tr = compute, types.SimpleNamespace(unload_model=lambda: None)

    def translate(self, texts, srcs):
        time.sleep(0.002 + 0.0005 * len(texts) * (0.8 if self.compute == "int8_float16" else 1.0))
        out = []
        for t in texts:
            o = "EN: " + t
            if self.compute == "int8_float16" and len(t) % 7 == 0:        # у int8_float16 небольшая доля отличий
                o += " ."
            out.append(tg._CAPPED if "당연히" in t and self.compute == "float16" else o)
        return out


tg.STRIP_EMOJI = True
out = tempfile.mkdtemp()
rep = B.main(["--out", out, "--batch-sizes", "1,4,16", "--max-calls", "6"], tg=tg,
             make_backend=lambda name, nllb, compute: Fake(compute))
assert set(rep["speed"]) == {1, 4, 16} and all(v["ratio"] > 1.0 for v in rep["speed"].values()), rep["speed"]   # fake int8 быстрее
q = rep["quality_AB"]
assert 0 < q["exact_pct"] < 100 and q["flags"]["A_capped"] >= 1, q
assert rep["quality_AA"]["exact_pct"] == 100.0                        # float16 сам с собой всегда идентичен
assert os.path.isfile(os.path.join(out, "report.json")) and os.path.isfile(os.path.join(out, "diff_examples.txt"))
v = "\n".join(B.verdict(rep))
assert "СКОРОСТЬ" in v and "КАЧЕСТВО" in v, v
print("✔ bench_compute_type: прогоны A-B-A, скорость, сравнение переводов, отчёт, вердикт")
