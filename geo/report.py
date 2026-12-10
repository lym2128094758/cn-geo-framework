from collections import Counter, defaultdict

from .metrics import agreement, average, visibility
from .pipeline import validate_votes
from .registry import require
from .store import read_rows, write_rows
from .tables import need_effects, tables

METRICS = ("CS", "PAWS", "V", "adoption", "support")
WEIGHTS = (0.5, 0.6, 0.7, 0.8, 0.9)


def facts(row, page, annotation):
    if annotation is None:
        return {"adoption": None, "support": None}
    validate_votes(annotation, allow_empty=True)
    registered = {f["id"] for f in page["facts"]}
    adopted = set(annotation["adopted"])
    require(adopted <= registered, "出现未登记的事实编号")
    statements = annotation["statements"]
    for st in statements:
        require(
            st["text"] in row["result"]["text"]
            and st["support"] in {"full", "partial", "none", "unavailable"},
            "陈述或出处判定无效",
        )
    supported = sum(st["support"] == "full" for st in statements)
    return {
        "adoption": len(adopted) / len(registered),
        "support": supported / len(statements) if statements else None,
        "adopted": len(adopted),
        "registered": len(registered),
        "supported": supported,
        "statements": len(statements),
    }


def summarize(records):
    result = {}
    for metric in METRICS:
        # A missing human annotation is pending, not a zero or a selective denominator.
        values = [r.get(metric) for r in records]
        if metric in {"adoption", "support"} and (
            not records or any("registered" not in r for r in records)
        ):
            result[metric] = None
        elif metric in {"adoption", "support"}:
            a, b = (
                ("adopted", "registered")
                if metric == "adoption"
                else ("supported", "statements")
            )
            denominator = sum(r[b] for r in records)
            result[metric] = (
                sum(r[a] for r in records) / denominator if denominator else None
            )
        else:
            result[metric] = average(values)
    return result


def report(pipe):
    out = pipe.store.work
    cfg = pipe.cfg
    notes_path = out / "answer-reviews.jsonl"
    notes = {}
    for entry in read_rows(notes_path) if notes_path.exists() else []:
        require(entry["answer_id"] not in notes, "重复回答核验")
        notes[entry["answer_id"]] = entry
    attempts = {tuple(r["task"]): r for r in pipe.store.records("given")}
    answers, pending, cells = [], [], []
    evidence = defaultdict(list)
    grouped = defaultdict(list)
    counts = defaultdict(lambda: {"planned": 0, "started": 0, "readable": 0})
    questions = pipe.questions
    for q, variant, profile, key in pipe.conditions("given"):
        qid, switch, pos, engine, entry, rep, rid = key
        condition = (qid, pos, engine, entry, switch)
        counts[condition]["planned"] += 1
        row = attempts.get(tuple(key))
        if not row:
            continue
        counts[condition]["started"] += 1
        if row["status"] != "ok":
            continue
        counts[condition]["readable"] += 1
        day = row["result"]["date"]
        values = visibility(row["result"]["text"], cfg["k"], pos)
        prior_note = pipe.store.latest("answer-review", row["id"])
        annotation = notes.get(row["id"], prior_note["result"] if prior_note else None)
        page = pipe.page(q["target"])
        values.update(facts(row, page, annotation))
        if annotation:
            revised = bool(prior_note and annotation != prior_note["result"])
            if revised:
                require(
                    annotation.get("supersedes") == prior_note["id"],
                    "回答核验修订需填 supersedes",
                )
            pipe.store.record(
                "answer-review",
                row["id"],
                {},
                lambda _: ("ok", annotation),
                renew=revised,
            )
            evidence[(engine, entry)].extend(
                st["votes"] for st in annotation["statements"]
            )
        else:
            pending.append(
                {
                    "answer_id": row["id"],
                    "question": qid,
                    "facts": page["facts"],
                    "body": row["result"]["text"],
                    "condition": key,
                }
            )
        record = {"answer_id": row["id"], "date": day, "key": key, **values}
        answers.append(record)
        grouped[condition].append(record)
    write_rows(out / "answer-review-requests.jsonl", pending)
    write_rows(out / "answer-scores.jsonl", answers)
    for cond, actual in counts.items():
        qid, pos, engine, entry, switch = cond
        if switch == "base":
            continue
        base_key = (qid, pos, engine, entry, "base")
        base_rows = grouped[base_key]
        changed_rows = grouped[cond]
        days = sorted({r["date"] for r in base_rows + changed_rows}) or [None]
        for day in days:
            left = [r for r in base_rows if r["date"] == day]
            right = [r for r in changed_rows if r["date"] == day]
            base = summarize(left)
            changed = summarize(right)
            delta = {
                m: changed[m] - base[m] if None not in (changed[m], base[m]) else None
                for m in METRICS
            }
            relative = {
                m: delta[m] / base[m] if delta[m] is not None and base[m] else None
                for m in METRICS[:3]
            }
            q = questions[qid]
            cells.append(
                {
                    "question": qid,
                    "need": q["need"],
                    "named": q["named"],
                    "position": pos,
                    "engine": engine,
                    "entry": entry,
                    "switch": switch,
                    "date": day,
                    "base": base,
                    "changed": changed,
                    "delta": delta,
                    "relative": relative,
                    "zero_baseline": [m for m in METRICS[:3] if base[m] == 0],
                    "base_readable": len(left),
                    "changed_readable": len(right),
                    "paired": bool(left and right),
                }
            )
    write_rows(out / "pairs.jsonl", cells)
    tables(cells, cfg, out)
    write_rows(
        out / "counts.jsonl", ({"condition": list(k), **v} for k, v in counts.items())
    )
    audits = []
    votes = []
    votes_by_switch = defaultdict(list)
    for record in pipe.store.records("rewrite"):
        check = pipe.store.latest("review", record["id"])
        if check and check["status"] in ("ok", "returned"):
            pairs = [st["votes"] for st in check["result"]["statements"]]
            votes.extend(pairs)
            votes_by_switch[record["task"][2]].extend(pairs)
        audits.append(
            {
                "rewrite_id": record["id"],
                "key": record["task"],
                "auto": record["status"],
                "review": check["status"] if check else None,
                "details": (record["result"] or {}).get("reasons"),
            }
        )
    write_rows(out / "rewrite-audit.jsonl", audits)
    review_summary = []
    for switch in cfg["switches"]:
        items = [r for r in audits if r["key"][2] == switch]
        passed = sum(r["auto"] == "ok" for r in items)
        alpha, flips = agreement(votes_by_switch[switch])
        review_summary.append(
            {
                "switch": switch,
                "versions_attempted": len(items),
                "auto_passed": passed,
                "auto_pass_rate": passed / len(items) if items else None,
                "status_counts": dict(Counter(r["auto"] for r in items)),
                "reasons": dict(
                    Counter(reason for r in items for reason in r["details"] or [])
                ),
                "alpha": alpha,
                "source_flip_rate": flips,
            }
        )
    write_rows(out / "review-summary.jsonl", review_summary)
    rewrite_alpha, rewrite_flips = agreement(votes)
    summary = []
    for group in sorted(
        {(x["engine"], x["entry"], x["named"], x["switch"]) for x in cells}
    ):
        engine, entry, named, switch = group
        rows = [
            x
            for x in cells
            if (x["engine"], x["entry"], x["named"], x["switch"]) == group
        ]
        alpha, flips = agreement(evidence[(engine, entry)])
        need_questions = defaultdict(lambda: defaultdict(list))
        for x in rows:
            if x["paired"]:
                need_questions[x["need"]][x["question"]].append(x)

        def aggregate(field, metric):
            if metric in {"support", "adoption"} and any(
                x[field][metric] is None for x in rows if x["paired"]
            ):
                return None
            return average(
                average(
                    average(r[field][metric] for r in question_rows)
                    for question_rows in questions_by_id.values()
                )
                for questions_by_id in need_questions.values()
            )

        deltas = {m: aggregate("delta", m) for m in METRICS}
        weighted = None
        if cfg.get("frequency"):
            weighted = {}
            weights = cfg["frequency"]["weights"]
            for m in METRICS:
                effects = need_effects(rows, m)
                denominator = sum(weights.get(n, 0) for n in effects)
                weighted[m] = (
                    sum(v * weights.get(n, 0) for n, v in effects.items()) / denominator
                    if denominator and deltas[m] is not None
                    else None
                )
        changed = {m: aggregate("changed", m) for m in ("adoption", "support")}
        gate = all(
            a is not None and a >= 0.800 and f <= 0.05
            for a, f in ((alpha, flips), (rewrite_alpha, rewrite_flips))
        )
        rejected = (
            deltas["V"] is not None
            and deltas["V"] > 0
            and deltas["support"] is not None
            and deltas["support"] < 0
        ) or any(
            deltas[m] is not None and deltas[m] < 0 for m in cfg["protected_facts"]
        )
        ready = gate and all(
            deltas[m] is not None for m in [cfg["objective"], *cfg["protected_facts"]]
        )
        summary.append(
            {
                "engine": engine,
                "entry": entry,
                "named": named,
                "switch": switch,
                "delta": deltas,
                "rewritten_facts": changed,
                "effective_needs": len(need_questions),
                "paired_cells": sum(x["paired"] for x in rows),
                "missing_cells": sum(not x["paired"] for x in rows),
                "answer_alpha": alpha,
                "answer_flip_rate": flips,
                "rewrite_alpha": rewrite_alpha,
                "frequency_delta": weighted,
                "frequency_source": cfg.get("frequency"),
                "rewrite_flip_rate": rewrite_flips,
                "versions": cfg["versions"],
                "status": (
                    "待复核" if not ready else ("退回" if rejected else "通过复核")
                ),
            }
        )
    write_rows(out / "summary.jsonl", summary)
    ranks = []
    for engine, entry, named in sorted(
        {(r["engine"], r["entry"], r["named"]) for r in summary}
    ):
        for weight in WEIGHTS:
            # Recompute V before averaging so non-computable PAWS cannot contribute CS alone.
            strategies = []
            for switch in cfg["switches"]:
                if switch == "限定显式化":
                    continue
                by_need = defaultdict(lambda: defaultdict(list))
                for x in cells:
                    if (x["engine"], x["entry"], x["named"], x["switch"]) != (
                        engine,
                        entry,
                        named,
                        switch,
                    ):
                        continue
                    means = []
                    for method in ("base", switch):
                        rs = grouped[
                            (x["question"], x["position"], engine, entry, method)
                        ]
                        means.append(
                            average(
                                weight * r["PAWS"] + (1 - weight) * r["CS"]
                                for r in rs
                                if r["date"] == x["date"] and r["PAWS"] is not None
                            )
                        )
                    if None not in means:
                        by_need[x["need"]][x["question"]].append(means[1] - means[0])
                delta = average(
                    average(average(values) for values in qs.values())
                    for qs in by_need.values()
                )
                if delta is not None:
                    strategies.append((switch, delta))
            ranks.append(
                {
                    "engine": engine,
                    "entry": entry,
                    "named": named,
                    "alpha": weight,
                    "ranking": sorted(strategies, key=lambda p: -p[1]),
                }
            )
    write_rows(out / "weights.jsonl", ranks)
    search_rows = []
    for q, var, profile, key in pipe.conditions("search"):
        row = pipe.store.latest("search", key)
        if row and row["status"] == "ok":
            search_rows.append(
                {
                    "key": key,
                    "answer_id": row["id"],
                    "named": q["named"],
                    **row["result"],
                }
            )
    write_rows(out / "search-observations.jsonl", search_rows)
