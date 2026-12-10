from datetime import datetime
from math import ceil

from .pages import snapshot, clean
from .provider import Exchange, trace_result, readable
from .quality import quality
from .registry import require
from .store import digest, dump, read_rows, write_rows


class Pipeline:
    def __init__(self, registration, store, retry=False):
        (
            self.base,
            self.cfg,
            self.questions,
            self.pages,
            self.constraints,
            self.switches,
            self.fingerprint,
        ) = registration
        self.store = store
        self.retry = retry
        self.main = [
            q
            for q in self.questions.values()
            if q.get("time") and q["split"] == "report"
        ]

    def register(self):
        for q in self.questions.values():
            self.store.record("questions", q["id"], {}, lambda _, q=q: ("ok", q))

    def capture(self):
        require(
            len(self.store.records("questions")) == len(self.questions),
            "请先运行 questions",
        )
        for pid, p in self.pages.items():
            self.store.record(
                "capture",
                pid,
                {"url": p["url"], "version": p["version"]},
                lambda _, p=p: snapshot(self.base, p),
                retry=self.retry,
            )

    def clean(self):
        for row in self.store.records("capture"):
            if row["status"] == "ok":
                p = self.pages[row["task"]]
                self.store.record(
                    "clean",
                    p["id"],
                    {"snapshot": row["id"]},
                    lambda _, p=p, row=row: clean(p, row["result"]),
                    retry=self.retry,
                )

    def page(self, pid):
        row = self.store.latest("clean", pid)
        return row["result"] if row and row["status"] == "ok" else None

    def variant_key(self, q, switch):
        pid = q["target"]
        key = [pid, self.pages[pid]["version"], switch]
        if switch == "关键词强化":
            key.append(q["id"])
        return key

    def tasks(self):
        tasks = {}
        for q in self.main:
            for switch in self.cfg["switches"]:
                key = self.variant_key(q, switch)
                tasks[tuple(key)] = (q, switch)
        return tasks

    def invoke(self, stage, key, profile, messages, exchange, process, context=None):
        prev = self.store.latest(stage, key)
        rejected = False
        if stage == "rewrite" and prev:
            review = self.store.latest("review", prev["id"])
            rejected = bool(review and review["status"] == "returned")
        if (
            prev
            and prev["status"] != "running"
            and not (
                self.retry and (rejected or prev["status"] in ("failed", "returned"))
            )
        ):
            return prev
        generation = prev["id"] if prev else 0
        if prev and prev["status"] == "running":
            generation = prev["request"]["generation"]
        request = {
            "stage": stage,
            "task": key,
            "profile": profile,
            "messages": messages,
            "run": self.fingerprint,
            "context": context,
            "generation": generation,
        }
        call = exchange.prepare(profile, request, generation)
        if call is None:
            return None
        return self.store.record(
            stage, key, request, lambda _: process(call()), retry=True, renew=rejected
        )

    def rewrite(self):
        queue = Exchange(self.store.work, "rewrite")
        try:
            for key, (q, switch) in self.tasks().items():
                page = self.page(q["target"])
                if not page:
                    continue
                body = page["body"]
                data = body
                if switch == "关键词强化":
                    data = f"问题原文\n{q['text']}\n网页标题\n{page['structure']['title']}\n洗净正文\n{body}"
                messages = [
                    {
                        "role": "system",
                        "content": self.constraints
                        + "\n"
                        + switch
                        + "。"
                        + self.switches[switch],
                    },
                    {"role": "user", "content": data},
                ]

                def process(row):
                    if row["kind"] != "answer":
                        raise ValueError("改写接口拒绝或失败，停止本批")
                    text = row.get("text", "")
                    status, reasons = quality(body, text, switch)
                    return status, {
                        "text": text[:4000] if status == "returned" else text,
                        "version": digest(text),
                        "structure": page["structure"],
                        "reasons": reasons,
                    }

                self.invoke(
                    "rewrite", list(key), self.cfg["rewrite"], messages, queue, process
                )
        finally:
            queue.save()

    def check(self):
        rows = self.store.records("rewrite")
        eligible = [r for r in rows if r["status"] in {"ok", "warning"}]
        # Freeze sampling against all registered tasks, independent of completion order.
        keys = sorted(self.tasks(), key=lambda k: digest([self.fingerprint, k]))
        sampled = {
            tuple(k) for k in keys[: ceil(len(keys) * self.cfg["review_fraction"])]
        }
        pending = []
        for row in eligible:
            key = row["task"]
            page = self.page(key[0])
            facts = page["facts"]
            text = row["result"]["text"]
            direct = {f["id"]: f["excerpt"] for f in facts if f["excerpt"] in text}
            needs_review = (
                row["status"] == "warning"
                or tuple(key) in sampled
                or len(direct) < len(facts)
            )
            data = {
                "rewrite_id": row["id"],
                "mapping": direct,
                "needs_review": needs_review,
                "auto_status": row["status"],
            }
            self.store.record("check", row["id"], {"key": key}, lambda _: ("ok", data))
            decision = self.store.latest("review", row["id"])
            if not decision and needs_review:
                pending.append(
                    {
                        "rewrite_id": row["id"],
                        "key": key,
                        "url": page["structure"]["url"],
                        "original": page["body"],
                        "facts": facts,
                        "rewrite": text,
                        "auto_status": row["status"],
                        "reasons": row["result"]["reasons"],
                    }
                )
        write_rows(self.store.work / "review-requests.jsonl", pending)

    def review(self):
        path = self.store.work / "reviews.jsonl"
        if not path.exists():
            self.check()
            return
        active = {r["id"]: r for r in self.store.records("rewrite")}
        for item in read_rows(path):
            rid = item["rewrite_id"]
            if rid not in active:
                continue
            row = active[rid]
            require(
                row["status"] in {"ok", "warning"} and self.store.latest("check", rid),
                "该版本未进入复核",
            )
            require(
                item["decision"] in ("ok", "returned") and item["reason"],
                "复核决定不完整",
            )
            validate_votes(item)
            if item["decision"] == "ok":
                page = self.page(row["task"][0])
                mapping = item["mapping"]
                require(
                    set(mapping) == {f["id"] for f in page["facts"]}
                    and all(v and v in row["result"]["text"] for v in mapping.values()),
                    "关键事实未完整映射到改写正文",
                )
            current = self.store.latest("review", rid)
            if current and current["result"] != item:
                prior = self.store.db.execute(
                    "SELECT id FROM attempts WHERE stage='review' AND result=?",
                    (dump(item),),
                ).fetchone()
                if prior:
                    continue
                require(
                    item.get("supersedes") == current["id"],
                    "复核修订需引用上一次复核尝试编号",
                )
            self.store.record(
                "review",
                rid,
                {},
                lambda _: (item["decision"], item),
                renew=bool(current and current["result"] != item),
            )
        self.check()

    def variant(self, q, switch):
        page = self.page(q["target"])
        if not page:
            return None
        if switch == "base":
            return {
                "text": page["body"],
                "version": page["structure"]["version"],
                "id": 0,
            }
        row = self.store.latest("rewrite", self.variant_key(q, switch))
        if not row or row["status"] not in {"ok", "warning"}:
            return None
        check = self.store.latest("check", row["id"])
        if not check:
            return None
        review = self.store.latest("review", row["id"])
        if (review and review["status"] != "ok") or (
            check["result"]["needs_review"] and not review
        ):
            return None
        return {**row["result"], "id": row["id"]}

    def conditions(self, stage):
        for q in self.main:
            for switch in ["base", *self.cfg["switches"]]:
                variant = self.variant(q, switch)
                positions = range(1, self.cfg["k"] + 1) if stage == "given" else [None]
                for profile in self.cfg["answers"]:
                    for pos in positions:
                        for rep in range(1, self.cfg["repeats"] + 1):
                            key = [
                                q["id"],
                                switch,
                                pos,
                                profile["engine"],
                                profile["entry"],
                                rep,
                                variant["id"] if variant else None,
                            ]
                            yield q, variant, profile, key

    def answers(self, stage):
        queue = Exchange(self.store.work, stage)
        try:
            for q, variant, profile, key in self.conditions(stage):
                if not variant:
                    continue
                messages = []
                if stage == "given":
                    pages = [self.page(pid) for pid in q["candidates"]]
                    if not all(pages):
                        continue
                    target = q["candidates"].index(q["target"])
                    pos = key[2] - 1
                    pages[target], pages[pos] = pages[pos], pages[target]
                    blocks = []
                    for i, page in enumerate(pages):
                        body = variant["text"] if i == pos else page["body"]
                        title = page["structure"]["title"]
                        blocks.append(f"来源 {i+1}\n{title}\n{body}")
                    messages.append(
                        {
                            "role": "system",
                            "content": "只依据下列页面回答，以【来源 1】这样的编号标出每一处依据，多来源连续标注。\n\n"
                            + "\n\n".join(blocks),
                        }
                    )
                messages.append({"role": "user", "content": q["text"]})

                def process(row):
                    if not readable(row):
                        return "failed", {
                            "reason": "不可读或接口失败",
                            "kind": row["kind"],
                        }
                    dt = datetime.fromisoformat(row["observed_at"])
                    require(dt.tzinfo is not None, "observed_at 必须含时区")
                    day = dt.date().isoformat()
                    start, end = self.cfg["dates"]
                    require(start <= day <= end, "回答实际日期超出登记窗口")
                    result = {
                        "text": row["text"],
                        "kind": row["kind"],
                        "date": day,
                        "version": variant["version"],
                        "observed_at": row["observed_at"],
                    }
                    if stage == "search":
                        result.update(
                            trace_result(
                                row.get("trace"),
                                self.pages[q["target"]]["url"],
                                variant["version"],
                            )
                        )
                    return "ok", result

                self.invoke(
                    stage,
                    key,
                    profile,
                    messages,
                    queue,
                    process,
                    {
                        "target_url": self.pages[q["target"]]["url"],
                        "page_version": variant["version"],
                        "versions": self.cfg["versions"],
                    },
                )
        finally:
            queue.save()


def validate_votes(item, *, allow_empty=False):
    reviewers = item["reviewers"]
    require(
        len(reviewers) == 2
        and len(set(reviewers)) == 2
        and all(reviewers)
        and item["producer"]
        and item["producer"] not in reviewers,
        "复核需两名独立人员",
    )
    statements = item["statements"]
    require(
        isinstance(statements, list) and (allow_empty or statements), "缺少陈述级判断"
    )
    for st in statements:
        require(
            st["text"]
            and len(st["votes"]) == 2
            and all(v["label"] and isinstance(v["sources"], list) for v in st["votes"]),
            "每条陈述需要两份判定与来源编号",
        )
