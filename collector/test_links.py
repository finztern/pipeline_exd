"""Самопроверка разбора хвоста ссылок: python3 test_links.py"""
import os, sys
os.environ.update({"LANG_FILTER": "", "URL_DEDUP_MODE": "off", "TRANSLATE": "false"})
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import collector as c

cases = [
    ("legacy",  "Text here\n--https://a.com/x\n--https://b.com/y",        "Text here", "\n--https://a.com/x\n--https://b.com/y"),
    ("formatA", "Text here -- https://a.com/x https://b.com/y",           "Text here", " -- https://a.com/x https://b.com/y"),
    ("formatA1","Great breakdown -- https://example.com/article",         "Great breakdown", " -- https://example.com/article"),
    ("inline",  "a -- https://a.com/x and then more words follow here",   "a -- https://a.com/x and then more words follow here", ""),
    ("plain",   "No links in this text at all",                           "No links in this text at all", ""),
    ("mediaB",  "Mi texto ‹‹media›› https://i.redd.it/x.jpg ‹‹/media››",  "Mi texto ‹‹media›› https://i.redd.it/x.jpg ‹‹/media››", ""),
]
for name, text, want_c, want_s in cases:
    got_c, got_s = c._split_links(text)
    assert (got_c, got_s) == (want_c, want_s), (name, got_c, got_s)
    assert got_c + got_s == text, name          # ничего не теряем: хвост + текст = исходник
print("✔ разбор хвоста ссылок (прежний формат, формат A, inline, media-блок)")
