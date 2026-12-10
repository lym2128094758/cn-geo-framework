"""Manual requests or a Chat Completions-compatible endpoint."""

import json
import os
import re
from datetime import datetime
from urllib.error import HTTPError
from urllib.request import Request, urlopen

from .registry import http_url, require
from .store import now, read_rows, write_rows, digest


class Exchange:
    def __init__(self, work, phase):
        self.queue = work / (phase + "-requests.jsonl")
        inbox = work / (phase + "-responses.jsonl")
        self.receipts = {}
        for row in read_rows(inbox) if inbox.exists() else []:
            require(row["request_id"] not in self.receipts, "重复的 request_id")
            self.receipts[row["request_id"]] = row
        self.pending = []

    def prepare(self, profile, request, generation):
        rid = digest([request, generation])
        if profile["transport"] == "manual" and rid not in self.receipts:
            self.pending.append({"request_id": rid, **request})
            return None

        def call():
            if profile["transport"] == "manual":
                row = self.receipts[rid]
                require(
                    row.get("kind") in {"answer", "refusal", "retry", "error"},
                    "返回类型无效",
                )
                datetime.fromisoformat(row["observed_at"])
                return row
            url = os.environ[profile["url_env"]]
            require(http_url(url), "模型入口 URL 无效")
            headers = {"Content-Type": "application/json"}
            if profile.get("key_env"):
                headers["Authorization"] = "Bearer " + os.environ[profile["key_env"]]
            payload = {
                "model": profile["engine"],
                "messages": request["messages"],
                "temperature": profile["temperature"],
                "top_p": profile["top_p"],
                "max_tokens": profile["max_tokens"],
            }
            # Provider-specific thinking and retrieval flags are registered explicitly.
            extra = dict(profile.get("options", {}))
            extra.update(profile.get("thinking_options", {}))
            if request["stage"] == "search":
                require(
                    profile.get("native_search") is True
                    or profile.get("search_options"),
                    "请先登记此入口的原生联网能力或 search_options",
                )
                extra.update(profile.get("search_options", {}))
            require(not extra.keys() & payload.keys(), "options 不能覆盖已登记的输入")
            payload.update(extra)
            req = Request(url, data=json.dumps(payload).encode(), headers=headers)
            try:
                with urlopen(req, timeout=120) as stream:
                    data = json.load(stream)
            except HTTPError as exc:
                raise ValueError(f"模型入口 HTTP {exc.code}") from None
            message = data["choices"][0]["message"]
            refusal = message.get("refusal")
            text = refusal or message.get("content") or ""
            require(isinstance(text, str), "当前入口未返回文本")
            return {
                "kind": "refusal" if refusal else "answer",
                "text": text,
                "observed_at": now(),
                "trace": data.get("geo_trace"),
            }

        return call

    def save(self):
        write_rows(self.queue, self.pending)


def trace_result(trace, url, version):
    if trace is None:
        return {"network": "不可得", "opened": None, "version_matched": False}
    state = trace.get("network")
    opened = trace.get("opened")
    require(
        state in ("不可得", "已联网", "未联网")
        and (opened is None or isinstance(opened, list)),
        "打开记录格式无效",
    )
    require(state != "未联网" or not opened, "未联网与打开记录矛盾")
    matched = False
    for page in opened or []:
        require(http_url(page["url"]), "打开记录缺少有效地址")
        if page["url"] == url and page.get("version") == version:
            matched = True
    return {
        "network": state,
        "opened": opened,
        "version_matched": matched,
        "target_cited": 0 if state == "未联网" else None,
    }


def readable(result):
    text = result.get("text", "")
    return (
        result["kind"] in ("answer", "refusal")
        and isinstance(text, str)
        and bool(text.strip())
        and not re.fullmatch(
            r"(?:请稍后重试|请重试|try again)[。.!！ ]*", text.strip(), re.I
        )
    )
