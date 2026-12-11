"""Сквозная проверка формы данных без GPU и моделей: настоящий код parser -> collector -> upipe/worker -> bpipe ->
process_batch, затем итоговый JSON проверяется по upload-schema.json и правилам гайда Exorde.
Модели (tag, process) заменены заглушками — проверяется структура данных, а не качество моделей.

  pip install numpy orjson aiohttp jsonschema langdetect opentelemetry-api
  pip install git+https://github.com/exorde-labs/exorde_data.git@full
  python3 tools/payload_check/e2e.py          # итоговые элементы: /tmp/payload_check_items.json
Код возврата 1, если найдены проблемы.
"""
import asyncio, os, sys, json, re, time, hashlib, importlib
os.environ.update(LANG_FILTER="en", LANG_BACKEND="langdetect", URL_DEDUP_MODE="off", NSFW_REDDIT_MODE="skip", TRANSLATE="false",
                  GPU_TRANSLATOR_URL="http://gpu.local/translate", MAIN_ADDRESS="0x"+"ab"*20)
HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, "..", ".."))
sys.path[:0] = [HERE + "/stubs", REPO+"/parser", REPO+"/collector", REPO+"/bpipe", REPO+"/transactioneer"]
import orjson, jsonschema
import tag, cupy, lab_initialization   # заглушки: модели/GPU не нужны для проверки формы данных
import post_item                              # parser (настоящий код)
import collector as c                         # collector
import bpipe as B                             # bpipe.py (до worker: у upipe свой exorde_compat)
import process_batch as PB
sys.path.insert(0, REPO + "/upipe")
import worker as W                            # upipe/worker.py
import transactioneer as tx
from exorde_data import Processed, Classification, Translation, Language, Translated, Keywords

def _process_stub(item, lab, depth, translation):
    tr = translation or Translation(language=Language("en"), translation=Translated(str(item.get("content", ""))))
    return Processed(classification=Classification(label="Social", score=0.62), translation=tr, top_keywords=Keywords(["a", "b"]), item=item)
W._process = _process_stub; W._lab = {}
now = int(time.time())
def cm(id_, body, parent, sub="photography", author="H0tpR0bL3m23", ts=now-300, **kw):
    d = {"id": id_, "name": "t1_"+id_, "body": body, "author": author, "created_utc": ts, "link_id": "t3_1uhjuvy",
         "parent_id": parent, "permalink": f"/r/{sub}/comments/1uhjuvy/best_angle/{id_}/", "subreddit": sub, "score": 1}
    d.update(kw); return d
def post(id_, title, selftext, sub="battlestations", ts=now-600, **kw):
    d = {"id": id_, "name": "t3_"+id_, "title": title, "selftext": selftext, "author": "deskbuilder", "created_utc": ts,
         "permalink": f"/r/{sub}/comments/{id_}/slug/", "subreddit": sub, "score": 482, "upvote_ratio": 0.98, "num_comments": 37}
    d.update(kw); return d

CASES = {
 "en_comment":        cm("ou8gehn", "Would be a nice angle honestly, I really like how the light falls here", "t3_1uhjuvy"),
 "en_reply_inline":   cm("ou8gh01", "See https://example.com/guide for the details of this wide angle technique", "t1_ou8gehn"),
 "en_post_links":     post("1uk9p2a", "New desk setup finished after months of work", "Here is the full parts list and how I did the cable management",
                          url_overridden_by_dest="https://example.com/partslist", thumbnail="https://b.thumbs.redditmedia.com/abc.jpg",
                          preview={"images":[{"source":{"url":"https://preview.redd.it/setup9x.jpg?width=1080&amp;s=abc"}}]}),
 "es_post_img":       post("1uk9p2x", "Mi nueva configuración de escritorio después de muchos meses de trabajo", "",
                          preview={"images":[{"source":{"url":"https://i.redd.it/setup9x.jpg"}}]}),
 "de_comment":        cm("ou8gz99", "Das ist wirklich ein sehr schöner Blickwinkel, danke für das Teilen mit uns allen", "t1_ou8gehn"),
 "entities":          cm("ou8gent", "Tom &amp; Jerry &gt; Tweety, and also &lt;b&gt; stays text in this comment", "t3_1uhjuvy"),
 "removed_selftext":  post("1uk9p2r", "Title survives while the body was removed by moderators", "[removed]"),
 "no_subreddit":      cm("ou8gnos", "A comment whose subreddit field is missing from the source object", "t3_1uhjuvy", sub=""),
 "str_false_flag":    post("1uk9p2f", "Post with a string false flag should still be collected fine", "some body text of the post", over_18="false"),
 "nsfw_post":         post("1uk9p2n", "Some title that is long enough for the filter", "body text of the post here", over_18=True),
 "deleted_author":    cm("ou8gdel", "A comment from a deleted account that still has plenty of text inside it", "t3_1uhjuvy", author="[deleted]"),
}
SRC = CASES
GPU, UP = [], []
async def main():
    async def fwd(item): UP.append(dict(item)); return True
    c.forward_to_upipe = fwd
    c._forward_gpu = lambda item, raw: GPU.append(dict(item))
    B._wake = asyncio.Event()
    c.GPU_BACKEND = True
    c.TRANSLATE = True
    c._tr_state.update({'ok': True, 'fill': 0.0, 'installed': frozenset({'es', 'de', 'en'})})
    import aiohttp; c._session = aiohttp.ClientSession()
    parsed = {}
    for name, raw in CASES.items():
        it = post_item.build_item(raw)
        if it is None: print(f"[parser] {name}: отброшен парсером"); continue
        parsed[name] = it
        item_for_collector = dict(it); item_for_collector["_case"] = name
        st = await c._process_item(item_for_collector)
        print(f"[collector] {name}: {st}")
    # перевод иностранных: эмуляция translator_gpu (_send_back)
    TR = {"es_post_img": "My new desktop setup after many months of work", "de_comment": "That is really a very nice angle, thanks for sharing it with all of us"}
    for it in GPU:
        UP.append({**{k: v for k, v in it.items() if k not in ("foreign_author","translate_route")}, "pretranslated": TR[it["_case"]]})
    finals = []
    for raw in UP:
        lang = (raw.get("detected_lang") or "").lower(); pre = raw.get("pretranslated"); content = str(raw.get("content", ""))
        tr = (lang.split("-")[0] if lang else "en", pre) if pre else (("en", content) if raw.get("lang_ok") and any(ch.isalpha() for ch in content) else None)
        payload = W.run(raw, tr)
        for k in ("username", "summary", "userprofile_url", "links_suffix"):
            pass
        import importlib.util
        # _copy_passthrough из реального upipe.py (без запуска сервиса)
        src = open(REPO+"/upipe/upipe.py", encoding="utf-8").read()
        m = re.search(r"PASSTHROUGH_FIELDS = \((.*?)\)", src); fields = re.findall(r'"(\w+)"', m.group(1))
        for k in fields:
            v = raw.get(k)
            if isinstance(v, str) and v: payload["item"][k] = v
        pic = raw.get("picture")
        if isinstance(pic, str) and pic.startswith(("http://","https://")): payload["item"]["picture"] = pic
        if pre: payload["translated"] = True
        class Req:
            async def json(self_): return payload
        resp = await B.handle_receive_item(Req())
        entry = B._pop_next()
        batch = [entry]
        out = PB.process_batch(batch, {})
        items = out["items"] if isinstance(out, dict) else out.items
        wire = orjson.loads(orjson.dumps(items, default=lambda o: float(o) if hasattr(o, "__float__") else str(o)))
        for w in wire: w["_case"] = raw.get("_case")
        finals.extend(wire)
    await c._session.close()
    return finals, parsed

finals, parsed = asyncio.run(main())
json.dump(finals, open("/tmp/payload_check_items.json", "w"), ensure_ascii=False, indent=1)
print("\nИТОГО элементов на отправку:", len(finals))
for f in finals:
    i = dict(f["item"]); print("\n———", f["_case"]); 
    for k in ("created_at","domain","url","language","title","raw_content","translated_content","summary","author","username","external_id","external_parent_id","picture","userprofile_url"):
        if k in i: print(f"  {k}: {json.dumps(i[k], ensure_ascii=False)[:150]}")
    print("  extra item keys:", sorted(set(i) - {"created_at","domain","url","language","title","raw_content","translated_content","summary","author","username","external_id","external_parent_id","picture","userprofile_url"}))
    a = f["analysis"]; print("  analysis keys:", sorted(a), "| source_type:", a["source_type"], "| label:", a["classification"], "| emb len:", len(a["embedding"]), "| collected_at:", f["collected_at"], "| top keys:", sorted(k for k in f if k!="_case"))

# ───────────── проверка итоговых элементов по схеме и гайду ─────────────
schema = json.load(open(HERE + "/ref/upload-schema.json"))
LABELS = set(json.load(open(HERE + "/ref/classification-labels.json")))
EMO = set(json.load(open(HERE + "/ref/emotion-keys.json")))
problems = []
def bad(case, msg): problems.append(f"{case}: {msg}")
# 1) схема целиком (как на сервере: один плохой элемент = весь батч)
env = {"items": [{k: v for k, v in f.items() if k != "_case"} for f in finals], "kind": "SPOTTING"}
errs = list(jsonschema.Draft7Validator(schema).iter_errors(env))
for e in errs: bad("SCHEMA", f"{list(e.path)}: {e.message[:120]}")
SRC_BY_CASE = CASES
for f in finals:
    case = f["_case"]; i = f["item"]; a = f["analysis"]; raw = SRC_BY_CASE[case]
    # 2) наша собственная валидация transactioneer
    r = tx._check({k: v for k, v in f.items() if k != "_case"}, time.time())
    if r: bad(case, f"transactioneer._check -> {r}")
    # 3) метаданные, раздел 3
    if i["created_at"] != time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(raw["created_utc"])): bad(case, "created_at != created_utc источника")
    if not i["url"].endswith(raw["permalink"]): bad(case, "url != permalink источника")
    if i["external_id"] != raw["name"]: bad(case, "external_id != name источника")
    par = i.get("external_parent_id", "<нет ключа>")
    want = raw.get("parent_id") if raw["name"].startswith("t1_") else None
    if par != want: bad(case, f"external_parent_id={par!r}, ожидалось {want!r}")
    if raw["author"] not in ("[deleted]",):
        if i.get("author") != hashlib.sha1(raw["author"].encode()).hexdigest(): bad(case, "author != sha1(username)")
        if i.get("username") != raw["author"]: bad(case, "username != автор источника")
    elif "author" in i or "username" in i: bad(case, "для [deleted] автор не должен отправляться")
    try:
        sm = json.loads(i["summary"]); assert isinstance(sm, dict)
        if set(sm) != {"score","upvote_ratio","num_comments","communityName","data_type"}: bad(case, f"ключи summary: {sorted(sm)}")
    except Exception: bad(case, "summary не JSON-объект в строке")
    if "platform" in i: bad(case, "отправлено поле platform")
    # 4) ссылки (раздел 4): каждая ссылка источника есть в raw_content; формат A
    links = post_item.extract_links(raw)
    for u in links:
        if u not in i["raw_content"]: bad(case, f"ссылка потеряна в raw_content: {u}")
    if " -- " in i["raw_content"] or "\n--http" in i["raw_content"]:
        if "\n--http" in i["raw_content"]: bad(case, "raw_content: прежний формат '\\n--url', а не формат A")
    # 5) translated_content
    if i["language"] == "en" and i["translated_content"] != i["raw_content"]: bad(case, "английский: translated_content != raw_content")
    if i["language"] != "en" and i["translated_content"] == i["raw_content"]: bad(case, "не-английский: перевод совпал с оригиналом")
    if i["language"] != "en":
        for u in links:
            if u not in i["translated_content"]: bad(case, f"ссылка потеряна в translated_content: {u}")
    if len(i["language"]) != 2: bad(case, f"language={i['language']!r} не ISO 639-1")
    # 6) picture: только картинка
    if "picture" in i and not post_item._is_image(i["picture"]) and "redd" not in i["picture"]: bad(case, f"picture не картинка: {i['picture']}")
    # 7) analysis
    if a["classification"]["label"] not in LABELS: bad(case, "label вне 15")
    if len(a["embedding"]) != 384 or min(a["embedding"]) == max(a["embedding"]): bad(case, "эмбеддинг некорректен")
    if set(a["emotion"]) != EMO: bad(case, "эмоции не 27 ключей")
    if a["source_type"] != "social": bad(case, f"source_type={a['source_type']}")
    if "userprofile_url" in i: bad(case, "userprofile_url сконструирован, а не взят из источника")
    if case == "entities" and i["raw_content"] != "Tom & Jerry > Tweety, and also <b> stays text in this comment": bad(case, f"HTML-сущности не раскрыты: {i['raw_content']!r}")
    if case == "removed_selftext" and "[removed]" in i["raw_content"]: bad(case, "[removed] попал в контент")
    if case == "no_subreddit": bad(case, "элемент без сабреддита не должен был дойти до отправки")
print("\n=========== РЕЗУЛЬТАТ ПРОВЕРКИ ===========")
print("элементов:", len(finals), "| проблем:", len(problems))
for p in problems: print(" ✗", p)
if not problems: print(" ✔ всё соответствует схеме и проверенным правилам гайда")
sys.exit(1 if problems else 0)
