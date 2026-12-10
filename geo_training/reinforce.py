"""One separately registered on-policy update from an adopted cold checkpoint."""

import math
import uuid
from collections import defaultdict
from statistics import fmean, pstdev

from geo.metrics import visibility
from geo.pipeline import validate_votes
from geo.provider import readable
from geo.quality import quality
from geo.registry import require
from geo.store import digest, read_rows, write_rows
from .cold import checkpoint
from .dataset import checksum, one, verify
from .evaluate import GUIDE, keyed
from .model import LocalModel


def gate(work, cfg, rl):
    require(rl and rl["enabled"] is True, "强化学习默认关闭，需单独登记")
    require(
        rl["metric"] in ("CS", "PAWS")
        and type(rl["candidates"]) is int
        and rl["candidates"] > 0
        and math.isfinite(rl["learning_rate"])
        and rl["learning_rate"] > 0,
        "强化学习登记无效",
    )
    folder, record = checkpoint(work, cfg, "cold")
    decision = one(work / "cold-decision.jsonl")
    require(
        decision["decision"] == "采用"
        and decision["checkpoint"] == record["id"] == rl["cold_checkpoint"],
        "需要同一份已经采用的冷启动权重",
    )
    verify(work, cfg, ["train.jsonl", "train-conditions.jsonl"])
    return folder


def advantages(group):
    if len(group) < 2:
        return None
    columns = [[r[k] for r in group] for k in ("result", "rule", "semantic")]
    if any(pstdev(col) == 0 for col in columns):
        return None
    normalized = [[(v - fmean(col)) / pstdev(col) for v in col] for col in columns]
    result = [sum(z) for z in zip(*normalized)]
    return [adv if r["passed"] else min(0, adv) for r, adv in zip(group, result)]


def sample(work, cfg, rl):
    folder = gate(work, cfg, rl)
    if (work / "rl-sampling.jsonl").exists():
        candidates(work, cfg, rl)
        return
    model = LocalModel(cfg, folder)
    rows = []
    eligible = {c["sample"] for c in read_rows(work / "train-conditions.jsonl")}
    for index, row in enumerate(read_rows(work / "train.jsonl")):
        if row["id"] not in eligible:
            continue
        for i in range(rl["candidates"]):
            seed = cfg["seed"] + index * rl["candidates"] + i
            text, action = model.generate(row, seed, sample_tokens=True)
            status, reasons = quality(row["source"], text, row["key"][2])
            rows.append(
                {
                    "candidate": digest([rl, row["id"], seed]),
                    "sample": row["id"],
                    "text": text,
                    "tokens": action,
                    "status": status,
                    "reasons": reasons,
                }
            )
    require(rows, "训练组缺少具有完整材料给定条件的候选页")
    write_rows(work / "rl-candidates.jsonl", rows)
    write_rows(
        work / "rl-sampling.jsonl",
        [
            {
                "registration": digest(rl),
                "candidates": checksum(work / "rl-candidates.jsonl"),
            }
        ],
    )


def candidates(work, cfg, rl):
    gate(work, cfg, rl)
    record = one(work / "rl-sampling.jsonl")
    require(
        record["registration"] == digest(rl)
        and record["candidates"] == checksum(work / "rl-candidates.jsonl"),
        "候选或强化学习登记已变化",
    )
    return read_rows(work / "rl-candidates.jsonl")


def plan(work, cfg, rl):
    rows = candidates(work, cfg, rl)
    review_file = work / "rl-candidate-reviews.jsonl"
    notes = keyed(read_rows(review_file), "candidate") if review_file.exists() else {}
    contexts = defaultdict(list)
    for c in read_rows(work / "train-conditions.jsonl"):
        contexts[c["sample"]].append(c)
    tasks = []
    for row in rows:
        note = notes.get(row["candidate"])
        row["reviewed"] = False
        if not note:
            continue
        validate_votes(note)
        require(
            len(note["rules"]) == 6
            and len(note["semantics"]) == 3
            and all(type(v) is bool for v in note["rules"] + note["semantics"])
            and note["decision"] in ("ok", "returned"),
            "需复核六条规则及三项语义判断",
        )
        row.update(
            reviewed=True,
            rule=fmean(note["rules"]),
            semantic=float(all(note["semantics"])),
            passed=row["status"] != "returned"
            and note["decision"] == "ok"
            and all(note["rules"])
            and all(note["semantics"]),
        )
        if not row["passed"]:
            continue
        for c in contexts[row["sample"]]:
            blocks = [
                f"来源 {i}\n{p['title']}\n{row['text'] if i==c['position'] else p['text']}"
                for i, p in enumerate(c["pages"], 1)
            ]
            for rep in range(1, cfg["assessment"]["repeats"] + 1):
                task = {
                    "kind": "given",
                    "candidate": row["candidate"],
                    "qid": c["qid"],
                    "need": c["need"],
                    "position": c["position"],
                    "k": len(blocks),
                    "repeat": rep,
                    "entry": cfg["assessment"],
                    "seed": cfg["seed"],
                    "messages": [
                        {
                            "role": "system",
                            "content": GUIDE + "\n\n" + "\n\n".join(blocks),
                        },
                        {"role": "user", "content": c["question"]},
                    ],
                }
                tasks.append({**task, "request_id": digest(task)})
    write_rows(work / "rl-given-requests.jsonl", tasks)
    return rows, tasks


def update(work, cfg, rl):
    rows, tasks = plan(work, cfg, rl)
    if (work / "rl-checkpoint.jsonl").exists():
        return checkpoint(work, cfg, "rl")[1]
    responses = keyed(read_rows(work / "rl-given-answers.jsonl"), "request_id")
    scores = defaultdict(list)
    for t in tasks:
        a = responses.get(t["request_id"])
        require(
            a
            and readable(a)
            and a["engine"] == t["entry"]["engine"]
            and a["entry"] == t["entry"]["entry"]
            and a["seed"] == t["seed"],
            "缺少可核材料给定逐次结果",
        )
        value = visibility(a["text"], t["k"], t["position"])[rl["metric"]]
        require(value is not None, "所选结果指标不可计算")
        scores[t["candidate"]].append(value)
    grouped = defaultdict(list)
    for row in rows:
        require(row["reviewed"], "还有待复核候选")
        measures = scores[row["candidate"]]
        require(not row["passed"] or measures, "合格候选缺少材料给定测量")
        row["result"] = fmean(measures) if measures else 0
        grouped[row["sample"]].append(row)
    active = []
    audits = []
    for sid, group in grouped.items():
        weights = advantages(group)
        audits.append(
            {
                "sample": sid,
                "skipped": weights is None,
                "advantages": weights,
                "candidates": [
                    {
                        k: r[k]
                        for k in ("candidate", "passed", "result", "rule", "semantic")
                    }
                    for r in group
                ],
            }
        )
        if weights is not None:
            active.extend(zip(group, weights))
    write_rows(work / "rl-group-audit.jsonl", audits)
    require(
        any(adv != 0 for _, adv in active), "所有组均跳过或优势为零，保留冷启动权重"
    )
    samples = keyed(read_rows(work / "train.jsonl"), "id")
    folder, _ = checkpoint(work, cfg, "cold")
    model = LocalModel(cfg, folder, trainable=True)
    opt = model.optimizer(rl["learning_rate"])
    opt.zero_grad()
    for row, adv in active:
        if adv:
            loss = (
                -adv
                * model.logprob(samples[row["sample"]]["messages"], row["tokens"])
                / len(active)
            )
            loss.backward()
    opt.step()
    destination = work / ("rl-" + uuid.uuid4().hex)
    files = model.save(destination)
    record = {
        "directory": destination.name,
        "files": files,
        "id": digest(files),
        "registration": digest(cfg),
        "rl_registration": digest(rl),
    }
    write_rows(work / "rl-checkpoint.jsonl", [record])
    return record
