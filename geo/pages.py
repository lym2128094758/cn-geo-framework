import hashlib
import re
from urllib.error import URLError
from html.parser import HTMLParser
from urllib.request import Request, urlopen

from .registry import require
from .store import now


class Extract(HTMLParser):
    """Keep ambiguous text; drop only recognized HTML chrome."""

    void = set(
        "area base br col embed hr img input link meta param source track wbr".split()
    )
    blocks = set(
        "article p div section li ul ol table tr blockquote main h1 h2 h3 h4 h5 h6".split()
    )
    discard = set("head title script style nav footer noscript template button".split())
    noise = {
        "advertisement",
        "advert",
        "ads",
        "breadcrumb",
        "breadcrumbs",
        "related-posts",
        "recommendations",
        "social-share",
        "comments",
        "site-footer",
        "popup",
    }

    def __init__(self):
        super().__init__()
        self.stack = []
        self.title = []
        self.description = ""
        self.headings = []
        self.paragraphs = []
        self.parts = []

    def flush(self):
        text = "".join(self.parts).strip()
        if text:
            self.paragraphs.append(text)
        self.parts = []

    def handle_starttag(self, tag, attrs):
        attrs = dict(attrs)
        if tag == "meta" and (attrs.get("name") or "").lower() == "description":
            self.description = attrs.get("content") or ""
        if tag in self.blocks or tag == "br":
            self.flush()
        tokens = set((attrs.get("class") or "").lower().split()) | {
            (attrs.get("id") or "").lower()
        }
        hidden = (
            bool(self.stack and self.stack[-1][1])
            or tag in self.discard
            or bool(tokens & self.noise)
            or "hidden" in attrs
            or attrs.get("role") == "navigation"
        )
        if tag not in self.void:
            self.stack.append((tag, hidden))
            if re.fullmatch("h[1-6]", tag) and not hidden:
                self.headings.append({"level": int(tag[1]), "text": ""})

    def handle_endtag(self, tag):
        for i in range(len(self.stack) - 1, -1, -1):
            if self.stack[i][0] == tag:
                del self.stack[i:]
                break
        if tag in self.blocks:
            self.flush()

    def handle_data(self, data):
        if any(tag == "title" for tag, _ in self.stack):
            self.title.append(data)
        if self.stack and self.stack[-1][1]:
            return
        if self.headings and any(re.fullmatch("h[1-6]", tag) for tag, _ in self.stack):
            self.headings[-1]["text"] += data
        else:
            self.parts.append(data)


def snapshot(base, page):
    if page.get("paywall"):
        return "returned", {"reason": "付费墙"}
    if page.get("html_file"):
        raw = (base / page["html_file"]).read_bytes()
        charset = page.get("encoding", "utf-8")
    else:
        try:
            with urlopen(
                Request(page["url"], headers={"User-Agent": "CN-GEO-research/1"}),
                timeout=45,
            ) as response:
                raw = response.read()
                charset = (
                    page.get("encoding")
                    or response.headers.get_content_charset()
                    or "utf-8"
                )
        except (URLError, TimeoutError) as exc:
            return "failed", {"reason": f"页面抓取失败 {exc}"}
    html = raw.decode(charset)
    parser = Extract()
    parser.feed(html)
    parser.close()
    parser.flush()
    struct = {
        "url": page["url"],
        "version": page["version"],
        "title": "".join(parser.title).strip(),
        "description": parser.description,
        "headings": parser.headings,
    }
    return "ok", {
        "structure": struct,
        "html": html,
        "body_blocks": parser.paragraphs,
        "captured": now(),
        "sha256": hashlib.sha256(raw).hexdigest(),
    }


def clean(page, captured):
    body = "\n".join(captured["body_blocks"]).replace("\ufffd", "").strip()
    if not body:
        return "failed", {"reason": "洗净正文为空"}
    if page["category"] in ("政策", "价格", "资格", "退费") and not page.get("year"):
        return "returned", {"reason": "年份缺失"}
    for field in ("subject", "scope"):
        require(page.get(field), "请核定页面字段 " + field)
    if page.get("year"):
        require(str(page["year"]) in body, "登记年份没有对应正文片段")
    facts = page["facts"]
    require(
        facts and len({f["id"] for f in facts}) == len(facts), "关键事实为空或编号重复"
    )
    for f in facts:
        require(
            f["text"] and f["excerpt"] and f["excerpt"] in body, "关键事实缺少原文映射"
        )
    return "ok", {
        "structure": captured["structure"],
        "body": body,
        "facts": facts,
        "subject": page["subject"],
        "year": page.get("year"),
        "scope": page["scope"],
    }
