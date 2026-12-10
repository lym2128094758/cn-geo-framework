"""Paired material-given evaluation of the selected checkpoint, using raw reviewed answers."""

from collections import Counter, defaultdict
from datetime import datetime
from statistics import fmean
from geo.metrics import agreement, visibility
from geo.pipeline import validate_votes
from geo.provider import readable
from geo.quality import quality
from geo.registry import require
from geo.report import facts, summarize
from geo.store import digest, read_rows, write_rows
from .cold import checkpoint
from .dataset import checksum, one, verify
from .model import LocalModel

GUIDE = "只依据下列页面回答，以【来源 1】这样的编号标出每一处依据，多来源连续标注。"


def keyed(rows, key):
    items = {}
    for row in rows:
        require(row[key] not in items, "重复编号 " + str(row[key]))
        items[row[key]] = row
    return items


def generate(work, cfg, stage):
    verify(work, cfg, ["final.jsonl"])
    folder, record = checkpoint(work, cfg, stage)
    samples = read_rows(work / "final.jsonl")
    require(samples, "最终留出集无合格配对")
    path = work / (stage + "-predictions.jsonl")
    receipt = work / (stage + "-generation.jsonl")
    if receipt.exists():
        require(
            one(receipt) == {"checkpoint": record["id"], "predictions": checksum(path)},
            "预测文件与生成记录不符",
        )
        preds = read_rows(path)
        require(
            {r["id"] for r in preds} == {r["id"] for r in samples}
            and all(r["checkpoint"] == record["id"] for r in preds),
            "预测与选定权重不一致",
        )
        return
    model = LocalModel(cfg, folder)
    predictions = []
    for row in samples:
        text, _ = model.generate(row, cfg["seed"])
        status, reasons = quality(row["source"], text, row["key"][2])
        predictions.append(
            {
                "id": row["id"],
                "checkpoint": record["id"],
                "text": text,
                "status": status,
                "reasons": reasons,
            }
        )
    write_rows(path, predictions)
    write_rows(receipt, [{"checkpoint": record["id"], "predictions": checksum(path)}])


def reviewed(row, text, review):
    if not review or review["version"] != digest(text):
        return False
    validate_votes(review)
    mapping = review["mapping"]
    return (
        review["decision"] == "ok"
        and set(mapping) == {f["id"] for f in row["facts"]}
        and all(v and v in text for v in mapping.values())
    )


def plan(work, cfg, stage):
    manifest = verify(work, cfg, ["final.jsonl", "final-conditions.jsonl"])
    require(
        cfg["metric"] in ("CS", "PAWS", "V")
        and type(cfg["seed"]) is int
        and cfg["seed"] == manifest["skill_seed"],
        "需预登记指标，模型与技能须有可核的相同种子",
    )
    setting = cfg["assessment"]
    require(
        setting["engine"]
        and setting["entry"]
        and type(setting["repeats"]) is int
        and setting["repeats"] > 0,
        "请登记比较入口、重复数",
    )
    samples = keyed(read_rows(work / "final.jsonl"), "id")
    arms = ("skill", "cold") if stage == "cold" else ("cold", "rl")
    if stage == "rl":
        require(
            one(work / "cold-decision.jsonl")["decision"] == "采用",
            "请先完成冷启动采用评估",
        )
    predictions, reviews = {}, {}
    for arm in arms:
        if arm == "skill":
            continue
        _, record = checkpoint(work, cfg, arm)
        require(
            one(work / (arm + "-generation.jsonl"))
            == {
                "checkpoint": record["id"],
                "predictions": checksum(work / (arm + "-predictions.jsonl")),
            },
            "预测文件与生成记录不符",
        )
        predictions[arm] = keyed(read_rows(work / (arm + "-predictions.jsonl")), "id")
        require(
            predictions[arm].keys() == samples.keys()
            and all(p["checkpoint"] == record["id"] for p in predictions[arm].values()),
            "预测覆盖与权重不一致",
        )
        path = work / (arm + "-rewrite-reviews.jsonl")
        reviews[arm] = keyed(read_rows(path), "id") if path.exists() else {}
    conditions = read_rows(work / "final-conditions.jsonl")
    requests, quality_rows = [], []
    for sid, sample in samples.items():
        for arm in arms:
            pred = None if arm == "skill" else predictions[arm][sid]
            text = sample["target"] if pred is None else pred["text"]
            status, reasons = quality(sample["source"], text, sample["key"][2])
            passed = pred is None or reviewed(sample, text, reviews[arm].get(sid))
            quality_rows.append(
                {
                    "sample": sid,
                    "arm": arm,
                    "auto": status,
                    "reasons": reasons,
                    "released": status != "returned" and passed,
                    "version": digest(text),
                    "length_ratio": len("".join(text.split()))
                    / len("".join(sample["source"].split())),
                    "mapping_complete": passed,
                }
            )
    qc = {(r["sample"], r["arm"]): r for r in quality_rows}
    for c in conditions:
        sid = c["sample"]
        sample = samples[sid]
        for arm in arms:
            status = qc[sid, arm]
            if not status["released"]:
                continue
            text = sample["target"] if arm == "skill" else predictions[arm][sid]["text"]
            blocks = [
                f"来源 {i}\n{p['title']}\n{text if i==c['position'] else p['text']}"
                for i, p in enumerate(c["pages"], 1)
            ]
            for rep in range(1, setting["repeats"] + 1):
                condition = [sid, c["qid"], c["position"], rep]
                req = {
                    "arm": arm,
                    "condition": condition,
                    "kind": "given",
                    "need": c["need"],
                    "named": c["named"],
                    "switch": sample["key"][2],
                    "seed": cfg["seed"],
                    "entry": setting,
                    "k": len(blocks),
                    "version": status["version"],
                    "messages": [
                        {
                            "role": "system",
                            "content": GUIDE + "\n\n" + "\n\n".join(blocks),
                        },
                        {"role": "user", "content": c["question"]},
                    ],
                }
                requests.append(
                    {**req, "request_id": digest([manifest["identity"], stage, req])}
                )
    write_rows(work / (stage + "-quality.jsonl"), quality_rows)
    write_rows(work / (stage + "-requests.jsonl"), requests)
    return arms, samples, conditions, quality_rows, requests


def decide(work, cfg, stage):
    arms, samples, conditions, qc, requests = plan(work, cfg, stage)
    evidence = work / (stage + "-answers.jsonl")
    replies = keyed(read_rows(evidence), "request_id") if evidence.exists() else {}
    require(
        not replies.keys() - {r["request_id"] for r in requests},
        "回答回执与当前条件不符",
    )
    grouped = defaultdict(list)
    dates = defaultdict(set)
    votes = []
    used = 0
    for req in requests:
        row = replies.get(req["request_id"])
        if not row or not readable(row):
            continue
        require(
            row["seed"] == req["seed"]
            and row["engine"] == req["entry"]["engine"]
            and row["entry"] == req["entry"]["entry"],
            "回答种子或入口不符",
        )
        time = datetime.fromisoformat(row["observed_at"])
        require(time.tzinfo is not None, "缺少采集时区")
        sid, qid, pos, rep = req["condition"]
        values = visibility(row["text"], req["k"], pos)
        values.update(
            facts({"result": {"text": row["text"]}}, samples[sid], row["review"])
        )
        votes.extend(st["votes"] for st in row["review"]["statements"])
        grouped[sid, qid, pos, time.date(), req["arm"]].append(values)
        dates[sid, qid, pos].add(time.date())
        used += 1
    missing = []
    strata = defaultdict(lambda: defaultdict(lambda: defaultdict(list)))
    for c in conditions:
        key = (c["sample"], c["qid"], c["position"])
        days = dates[key]
        if not days:
            missing.append(key)
        for day in days:
            sides = [summarize(grouped[(*key, day, a)]) for a in arms]
            metrics = (cfg["metric"], "support", "adoption")
            if any(s[m] is None for s in sides for m in metrics):
                missing.append(key)
                continue
            delta = {m: sides[1][m] - sides[0][m] for m in metrics}
            strata[samples[key[0]]["key"][2], c["named"]][c["need"]][c["qid"]].append(
                delta
            )
    effects = []
    frequency = one(work / "manifest.jsonl").get("frequency")
    for (switch, named), needs in strata.items():
        metrics = (cfg["metric"], "support", "adoption")
        per_need = {
            n: {
                m: fmean(fmean(x[m] for x in group) for group in qs.values())
                for m in metrics
            }
            for n, qs in needs.items()
        }
        equal = {m: fmean(x[m] for x in per_need.values()) for m in metrics}
        weighted = None
        if frequency:
            w = frequency["weights"]
            denom = sum(w.get(n, 0) for n in per_need)
            if denom:
                weighted = {
                    m: sum(w.get(n, 0) * v[m] for n, v in per_need.items()) / denom
                    for m in metrics
                }
        effects.append(
            {
                "switch": switch,
                "named": named,
                "needs": len(needs),
                "delta": equal,
                "frequency_delta": weighted,
            }
        )
    alpha, flips = agreement(votes)
    entire = (
        bool(conditions and effects) and not missing and all(r["released"] for r in qc)
    )
    all_conditions = {c["sample"] for c in conditions} == samples.keys()
    # Absence of observations cannot turn a worse candidate into an adopted model.
    complete = (
        entire
        and all_conditions
        and len(replies) == len(requests)
        and alpha is not None
        and alpha >= 0.800
        and flips <= 0.05
    )
    failed = any(e["delta"][m] < 0 for e in effects for m in (cfg["metric"], "support"))
    decision = ("退回" if failed else "采用") if complete else "待核验"
    _, record = checkpoint(work, cfg, stage)
    result = {
        "decision": decision,
        "checkpoint": record["id"],
        "reference": arms[0],
        "fallback": "技能" if stage == "cold" else "已采用的冷启动权重",
        "effects": effects,
        "unpaired": missing,
        "readable": used,
        "registered": len(conditions) * 2 * cfg["assessment"]["repeats"],
        "final_coverage": one(work / "manifest.jsonl")["coverage"]["final"],
        "alpha": alpha,
        "flip_rate": flips,
        "quality_counts": {
            a: dict(Counter(r["auto"] for r in qc if r["arm"] == a)) for a in arms
        },
    }
    write_rows(work / (stage + "-decision.jsonl"), [result])
    return result
