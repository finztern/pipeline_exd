import html
import json
from datetime import datetime, timezone

import requests

COLLECTOR_URL = "http://localhost:9000"
DELETED = {"[deleted]", "[removed]", ""}


def iso(ts) -> str:
    return datetime.fromtimestamp(float(ts), tz=timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def extract_links(c: dict) -> list[str]:
    urls = []

    def add(u):
        if isinstance(u, str):
            u = html.unescape(u).strip()
            if u.startswith(("http://", "https://")) and u not in urls:
                urls.append(u)

    add(c.get("url_overridden_by_dest"))
    add(c.get("url"))
    add(c.get("thumbnail"))
    for im in (c.get("preview") or {}).get("images", []):
        add((im.get("source") or {}).get("url"))
        for v in (im.get("variants") or {}).values():
            add((v.get("source") or {}).get("url"))
    for m in (c.get("media_metadata") or {}).values():
        if isinstance(m, dict):
            s = m.get("s") or {}
            add(s.get("u") or s.get("gif") or s.get("mp4"))
    for key in ("secure_media", "media"):
        mm = c.get(key) or {}
        add((mm.get("reddit_video") or {}).get("fallback_url"))
        add((mm.get("oembed") or {}).get("url"))
    return urls


NSFW_KEYS = ("over_18", "over18", "link_over_18")
_IMG_HOSTS = ("i.redd.it", "preview.redd.it", "external-preview.redd.it", "i.imgur.com")
_IMG_EXT = (".jpg", ".jpeg", ".png", ".gif", ".webp")


def _flag(v) -> bool:
    """Строки "false"/"0"/"" — это «нет», а не истина."""
    if isinstance(v, str):
        return v.strip().lower() in ("1", "true", "yes", "y")
    return bool(v)


def _is_image(u) -> bool:
    if not isinstance(u, str) or not u.startswith(("http://", "https://")):
        return False
    rest = u.split("://", 1)[1]
    host, _, path = rest.partition("/")
    return host.lower() in _IMG_HOSTS or path.split("?", 1)[0].lower().endswith(_IMG_EXT)


def pick_picture(c: dict) -> str:
    """picture — только реальная картинка поста. url_overridden_by_dest у link-постов ведёт на статью, не на картинку."""
    u = c.get("url_overridden_by_dest")
    if _is_image(u):
        return html.unescape(u)
    for im in (c.get("preview") or {}).get("images", []):
        s = html.unescape(((im.get("source") or {}).get("url")) or "")
        if s.startswith(("http://", "https://")):
            return s
    t = c.get("thumbnail") or ""
    return t if t.startswith(("http://", "https://")) else ""


def build_item(c: dict) -> dict | None:
    # Гайд Exorde (hard rule): NSFW собирать нельзя. У постов есть over_18; у комментариев флага обычно нет —
    # их сабреддит проверяет collector (NSFW_REDDIT_MODE=check), а если ваш парсер знает флаг, он отсекается здесь.
    if any(_flag(c.get(k)) for k in NSFW_KEYS):
        return None
    is_post = c.get("name", "").startswith("t3_") or "title" in c and "body" not in c
    author = c.get("author") or ""
    # Reddit в JSON экранирует & < > (&amp; &lt; &gt;), а на странице видны обычные символы — берём текст как на странице
    title = html.unescape(c.get("title") or "").strip()
    text = html.unescape((c.get("selftext") if is_post else c.get("body")) or "").strip()
    if text in DELETED:
        text = ""                                  # "[removed]" — не контент (у поста остаётся заголовок)
    content = f"{title}\n{text}".strip() if is_post else text
    if not content:
        return None
    subreddit = str(c.get("subreddit") or "").strip()
    if not subreddit:
        return None                                # communityName не может быть пустым ("r/")

    ext_id = c.get("name") or (("t3_" if is_post else "t1_") + c["id"])
    permalink = c.get("permalink") or ""
    url = permalink if permalink.startswith("http") else "https://www.reddit.com" + permalink

    links = [u for u in extract_links(c) if u != url and u not in content]
    if links:
        content += " -- " + " ".join(links)          # формат A из гайда: текст, " -- ", URL через пробел

    summary = {
        "score": str(c.get("score", c.get("ups", ""))),
        "upvote_ratio": str(c.get("upvote_ratio", "")),
        "num_comments": str(c.get("num_comments", "")),
        "communityName": "r/" + subreddit,
        "data_type": "post" if is_post else "comment",
    }

    item = {
        "content": content,
        "created_at": iso(c["created_utc"]),
        "domain": "reddit.com",
        "url": url,
        "external_id": ext_id,
        "summary": json.dumps(summary, ensure_ascii=False),
    }
    if is_post:
        item["title"] = title
    elif c.get("parent_id"):
        item["external_parent_id"] = c["parent_id"]
    if author not in DELETED:
        item["author"] = author
        item["username"] = author
    pic = pick_picture(c) if is_post else ""
    if pic:
        item["picture"] = pic
    return item


def post_item(item: dict) -> dict:
    r = requests.post(f"{COLLECTOR_URL}/store_item", json=item, timeout=10)
    r.raise_for_status()
    return r.json()


def post_items(items: list[dict]) -> dict:
    r = requests.post(f"{COLLECTOR_URL}/store_items", json=items, timeout=30)
    r.raise_for_status()
    return r.json()


if __name__ == "__main__":
    with open("comments.json", encoding="utf-8") as f:
        raw = json.load(f)
    items = [i for i in (build_item(c) for c in raw) if i]
    print(post_items(items))
