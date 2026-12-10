import json
import os
import sqlite3
import tempfile
import threading
import unittest
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from unittest.mock import patch

from geo.__main__ import execute
from geo.metrics import agreement, visibility
from geo.pipeline import validate_votes
from geo.provider import Exchange, trace_result
from geo.tables import sign_probability
from geo.quality import quality
from geo.store import read_rows, write_rows

ROOT = Path(__file__).resolve().parents[1]
BODY = "申请前应核对本年度公告中的材料清单，提交资料时保留回执。" * 4
TEXT = "请核对材料。可以提交申请。"
PROFILE = {
    "engine": "离线验收",
    "entry": "人工导入",
    "transport": "manual",
    "top_p": 1,
    "max_tokens": 300,
    "temperature": 0,
    "thinking": "关闭",
}


class Scoring(unittest.TestCase):
    def test_five_worked_examples(self):
        three = (
            "甲" * 30
            + "。【来源 1】"
            + "乙" * 30
            + "。【来源 1】【来源 2】"
            + "丙" * 30
            + "。"
        )
        for text, expected in [
            (three, (2 / 3, 0.609102, 0.626371)),
            ("可读正文，没有任何来源标注", (0, 0, 0)),
            ("甲。乙。丙丁。【来源 1】", (1, 0.374297, 0.562008)),
            ("可申请。【来源 1】【来源 1】【来源 2】", (2 / 3, 0.5, 0.55)),
            ("OK 2026.【来源 1】", (1, None, None)),
        ]:
            with self.subTest(text=text):
                result = visibility(text, 2, 1)
                for key, value in zip(("CS", "PAWS", "V"), expected):
                    if value is None:
                        self.assertIsNone(result[key])
                    else:
                        self.assertAlmostEqual(result[key], value, places=6)

    def test_citation_positions_and_unknown(self):
        r = visibility("甲。\n【来源 2】乙乙。【来源 7】", 2, 2)
        self.assertEqual(r["unknown"], ["【来源 7】"])
        self.assertEqual(r["CS"], 1)
        self.assertLess(r["PAWS"], 0.6)

    def test_quality_boundaries(self):
        for n, status in (
            (74, "returned"),
            (75, "warning"),
            (77, "warning"),
            (80, "ok"),
            (120, "ok"),
            (121, "warning"),
            (135, "warning"),
            (136, "returned"),
        ):
            self.assertEqual(quality("甲" * 100, "甲" * n, "流畅性")[0], status)
        self.assertEqual(quality("甲" * 100, "甲" * 130, "结构化摘要")[0], "ok")
        self.assertEqual(quality("甲" * 100, "甲" * 99 + "9", "量化表达")[0], "warning")
        self.assertEqual(
            quality("甲" * 100, "甲" * 95 + "“乙”", "直接引语")[0], "warning"
        )

    def test_search_requires_version(self):
        url = "https://example.invalid/page"
        self.assertEqual(trace_result(None, url, "b")["network"], "不可得")
        self.assertFalse(
            trace_result({"network": "已联网", "opened": [{"url": url}]}, url, "b")[
                "version_matched"
            ]
        )
        self.assertTrue(
            trace_result(
                {"network": "已联网", "opened": [{"url": url, "version": "b"}]},
                url,
                "b",
            )["version_matched"]
        )

    def test_agreement(self):
        a, b = {"label": "保留", "sources": [1]}, {"label": "部分", "sources": [2]}
        self.assertEqual(agreement([(a, a), (b, b)]), (1, 0))
        self.assertEqual(agreement([(a, a)]), (None, 0))
        with self.assertRaises(ValueError):
            validate_votes(
                {"reviewers": ["甲", "甲"], "producer": "乙", "statements": []}
            )

    def test_registered_sign_test(self):
        self.assertEqual(sign_probability([1, 1, 1, 0], "increase"), (0.125, 3))
        self.assertEqual(sign_probability([1, 1, 1, 0], "two-sided"), (0.25, 3))

    def test_http_adapter(self):
        received = []

        class Handler(BaseHTTPRequestHandler):
            def do_POST(inner):
                received.append(
                    json.loads(inner.rfile.read(int(inner.headers["Content-Length"])))
                )
                inner.send_response(200)
                inner.end_headers()
                inner.wfile.write(b'{"choices":[{"message":{"content":"ok"}}]}')

            def log_message(inner, *args):
                pass

        with HTTPServer(
            ("127.0.0.1", 0), Handler
        ) as server, tempfile.TemporaryDirectory() as temp:
            worker = threading.Thread(target=server.handle_request, daemon=True)
            worker.start()
            profile = {
                **PROFILE,
                "transport": "http",
                "url_env": "GEO_TEST_URL",
                "thinking_options": {"thinking": {"type": "disabled"}},
                "search_options": {"web_search": True},
            }
            request = {
                "stage": "search",
                "messages": [{"role": "user", "content": "原问题"}],
            }
            with patch.dict(
                os.environ, GEO_TEST_URL=f"http://127.0.0.1:{server.server_port}/chat"
            ):
                response = Exchange(Path(temp), "search").prepare(profile, request, 0)()
            worker.join(5)
            self.assertEqual(response["text"], "ok")
            self.assertTrue(received[0]["web_search"])
            self.assertEqual(received[0]["messages"], request["messages"])
            self.assertEqual(
                received[0]["thinking"], profile["thinking_options"]["thinking"]
            )


class Workflow(unittest.TestCase):
    def setUp(self):
        t = tempfile.TemporaryDirectory()
        self.addCleanup(t.cleanup)
        self.base = Path(t.name)
        self.work = self.base / "outputs/run"
        self.path = self.base / "run.json"
        cfg = json.loads((ROOT / "run.example.json").read_text(encoding="utf-8"))
        cfg.update(
            question_count=2,
            named_count=1,
            unnamed_count=1,
            k=2,
            repeats=1,
            dates=["2026-01-01", "2026-01-02"],
            entity="甲校",
            intents=["申请"],
            switches=["流畅性", "关键词强化"],
            review_fraction=0,
            objective="V",
            correction="holm",
            rewrite=PROFILE,
            answers=[PROFILE],
            questions="q.jsonl",
            pages="p.jsonl",
        )
        cfg["versions"] = dict.fromkeys(cfg["versions"], "验收")
        self.path.write_text(json.dumps(cfg), encoding="utf-8")
        q = {
            "id": "q",
            "text": "  甲校怎样提交？",
            "need": "n",
            "intent": "申请",
            "source": "https://example.invalid/q",
            "title": "原问题",
            "collector": "登记人",
            "time": "2026-01-01",
            "target": "p1",
            "surface": "全称",
            "split": "report",
            "candidates": ["p2", "p1"],
        }
        write_rows(
            self.base / "q.jsonl",
            [q, {**q, "id": "q2", "surface": "无", "text": "怎样提交？"}],
        )
        pages = []
        for i in (1, 2):
            name = f"p{i}"
            html = f"<title>材料{i}</title><nav>菜单</nav><h1>申请</h1><article><p>{BODY}</p></article>"
            (self.base / (name + ".html")).write_text(html, encoding="utf-8")
            pages.append(
                {
                    "id": name,
                    "html_file": name + ".html",
                    "url": "https://example.invalid/" + name,
                    "version": "原版",
                    "category": "其他",
                    "subject": "某校",
                    "scope": "申请人",
                    "facts": [
                        {"id": "f", "text": "提交资料时保留回执", "excerpt": "保留回执"}
                    ],
                }
            )
        write_rows(self.base / "p.jsonl", pages)

    def run_stage(self, stage, retry=False):
        execute(self.path, stage, retry)

    def submit(self, stage, make, append=False):
        requests = read_rows(self.work / (stage + "-requests.jsonl"))
        responses = self.work / (stage + "-responses.jsonl")
        rows = read_rows(responses) if append else []
        for req in requests:
            rows.append(
                {
                    "request_id": req["request_id"],
                    "observed_at": "2026-01-01T12:00:00+08:00",
                    "kind": "answer",
                    **make(req),
                }
            )
        write_rows(responses, rows)
        return requests

    def test_full_flow_resume_and_last_attempt(self):
        self.run_stage("run")
        reqs = self.submit("rewrite", lambda _: {"text": BODY})
        self.assertEqual(len(reqs), 3)
        for req in reqs:
            inputs = req["messages"][-1]["content"]
            self.assertEqual("问题原文" in inputs, req["task"][2] == "关键词强化")
            self.assertNotIn("菜单", inputs)
        self.run_stage("run")
        reqs = self.submit("given", lambda req: {"text": TEXT + "【来源 1】"})
        self.assertEqual(len(reqs), 12)
        for req in reqs:
            self.assertEqual(
                req["messages"][-1]["content"],
                "  甲校怎样提交？" if req["task"][0] == "q" else "怎样提交？",
            )
            title = req["messages"][0]["content"].split("来源 1\n")[1].splitlines()[0]
            self.assertEqual(title, "材料1" if req["task"][2] == 1 else "材料2")
        reqs = self.submit("search", lambda _: {"text": TEXT})
        self.assertTrue(all(len(req["messages"]) == 1 for req in reqs))
        self.run_stage("run")
        paired = read_rows(self.work / "pairs.jsonl")
        self.assertEqual(len(paired), 8)
        self.assertTrue(all(r["paired"] and r["delta"]["V"] == 0 for r in paired))
        self.assertTrue(
            all(
                "V" not in r for r in read_rows(self.work / "search-observations.jsonl")
            )
        )
        before = read_rows(self.work / "attempts.jsonl")
        self.run_stage("run")
        self.assertEqual(before, read_rows(self.work / "attempts.jsonl"))
        result = read_rows(self.work / "rewrite.jsonl")[0]
        review = {
            "rewrite_id": result["id"],
            "reviewers": ["A", "B"],
            "producer": "C",
            "decision": "returned",
            "reason": "复核退回",
            "statements": [
                {
                    "text": "保留回执",
                    "votes": [
                        {"label": "退回", "sources": [1]},
                        {"label": "退回", "sources": [1]},
                    ],
                }
            ],
        }
        write_rows(self.work / "reviews.jsonl", [review])
        self.run_stage("review")
        self.run_stage("rewrite", True)
        reqs = self.submit("rewrite", lambda _: {"text": "太短"}, append=True)
        self.assertEqual(len(reqs), 1)
        self.run_stage("rewrite", True)
        self.run_stage("score")
        cells = read_rows(self.work / "pairs.jsonl")
        self.assertTrue(
            all(
                not r["paired"] and r["delta"]["V"] is None
                for r in cells
                if r["switch"] == result["task"][2]
            )
        )
        self.assertTrue(read_rows(self.work / "returns.jsonl"))

    def test_freeze_and_strict_registration(self):
        self.run_stage("questions")
        cfg = json.loads(self.path.read_text())
        cfg["repeats"] = 2
        self.path.write_text(json.dumps(cfg), encoding="utf-8")
        with self.assertRaises(ValueError):
            self.run_stage("questions")

    def test_interrupted_receipt_recovery(self):
        self.run_stage("run")
        self.submit("rewrite", lambda _: {"text": BODY})
        self.run_stage("rewrite")
        first = read_rows(self.work / "rewrite.jsonl")[0]
        db = sqlite3.connect(self.work / "state.sqlite")
        with db:
            db.execute(
                "UPDATE attempts SET status='running',finished=NULL,result=NULL WHERE id=?",
                (first["id"],),
            )
        db.close()
        self.run_stage("rewrite")
        self.assertEqual(read_rows(self.work / "rewrite-requests.jsonl"), [])
        records = read_rows(self.work / "attempts.jsonl")
        old = next(r for r in records if r["id"] == first["id"])
        self.assertEqual(old["result"]["reason"], "interrupted")
        self.assertTrue(
            all(r["status"] == "ok" for r in read_rows(self.work / "rewrite.jsonl"))
        )

    def test_warning_and_human_gate(self):
        self.run_stage("run")
        self.submit("rewrite", lambda _: {"text": BODY[: int(0.77 * len(BODY))]})
        self.run_stage("run")
        pending = read_rows(self.work / "review-requests.jsonl")
        self.assertEqual(len(pending), 3)
        self.assertTrue(
            all(
                r["task"][1] == "base"
                for r in read_rows(self.work / "given-requests.jsonl")
            )
        )
        statements = [
            {"text": "保留回执", "votes": [{"label": "正确", "sources": [1]}] * 2},
            {"text": "核对", "votes": [{"label": "可定位", "sources": [1]}] * 2},
        ]
        reviews = [
            {
                "rewrite_id": r["rewrite_id"],
                "reviewers": ["甲", "乙"],
                "producer": "丙",
                "reason": "逐条核验",
                "decision": "ok",
                "mapping": {"f": "保留回执"},
                "statements": statements,
            }
            for r in pending
        ]
        write_rows(self.work / "reviews.jsonl", reviews)
        self.run_stage("run")
        self.submit("given", lambda _: {"text": TEXT})
        self.run_stage("run")
        pending = read_rows(self.work / "answer-review-requests.jsonl")
        answers = [
            {
                "answer_id": r["answer_id"],
                "adopted": [],
                "reviewers": ["甲", "乙"],
                "producer": "丙",
                "statements": [
                    {
                        "text": s,
                        "votes": [{"label": label, "sources": []}] * 2,
                        "support": "unavailable",
                    }
                    for s, label in (
                        ("请核对材料。", "建议"),
                        ("可以提交申请。", "陈述"),
                    )
                ],
            }
            for r in pending
        ]
        write_rows(self.work / "answer-reviews.jsonl", answers)
        self.run_stage("score")
        summary = read_rows(self.work / "summary.jsonl")
        self.assertTrue(
            all(
                r["status"] == "通过复核" and r["rewritten_facts"]["support"] == 0
                for r in summary
            )
        )
