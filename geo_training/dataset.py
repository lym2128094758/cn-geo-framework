import hashlib
from collections import defaultdict

from geo.pipeline import Pipeline, validate_votes
from geo.quality import quality
from geo.registry import load, require
from geo.store import Store, digest, read_rows, run_lock, write_rows

SPLITS = ("train", "early", "final")


def one(path):
    rows = read_rows(path)
    require(len(rows) == 1, f"无效的登记文件 {path.name}")
    return rows[0]


def checksum(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def export_pairs(pipe, config, work):
    cfg = pipe.cfg
    assignment = config["needs"]
    require(
        set(assignment) == {q["need"] for q in pipe.main}
        and set(assignment.values()) <= set(SPLITS),
        "请为每个报告需求登记唯一分组",
    )
    tuned = set(config["skill_development_needs"])
    tuned.update(
        q["need"] for q in pipe.questions.values() if q["split"] == "development"
    )
    require(
        not any(assignment.get(n) in ("early", "final") for n in tuned),
        "早停或最终留出需求参与过技能调整",
    )
    selected = config["switches"]
    require(
        selected
        and len(selected) == len(set(selected))
        and set(selected) <= set(cfg["switches"])
        and "限定显式化" not in selected,
        "请选择本轮八个可见度开关中的已登记开关",
    )
    contexts = defaultdict(list)
    for q in pipe.main:
        for switch in selected:
            contexts[tuple(pipe.variant_key(q, switch))].append(q)
    output = {part: [] for part in SPLITS}
    exclusions = []
    for key, questions in contexts.items():
        switch = key[2]
        needs = sorted({q["need"] for q in questions})
        partitions = {assignment[n] for n in needs}
        row = pipe.store.latest("rewrite", list(key))
        page = pipe.page(key[0])
        review = pipe.store.latest("review", row["id"]) if row else None
        reason = None
        if not page or not row or row["status"] not in ("ok", "warning"):
            reason = "缺少合格改写"
        elif (
            not review
            or review["status"] != "ok"
            or not pipe.variant(questions[0], switch)
        ):
            reason = "未经双人复核放行"
        elif len(partitions) != 1:
            reason = "同一改写跨数据分组"
        else:
            item = review["result"]
            validate_votes(item)
            mapping = item["mapping"]
            text = row["result"]["text"]
            if set(mapping) != {f["id"] for f in page["facts"]} or not all(
                f["excerpt"]
                and f["excerpt"] in page["body"]
                and mapping.get(f["id"])
                and mapping[f["id"]] in text
                for f in page["facts"]
            ):
                reason = "出处映射缺失"
            elif quality(page["body"], text, switch)[0] == "returned":
                reason = "改写未过硬性检查"
        if reason:
            exclusions.append({"key": key, "needs": needs, "reason": reason})
            continue
        part = partitions.pop()
        output[part].append(
            {
                "id": digest([pipe.fingerprint, key, row["id"]]),
                "key": key,
                "needs": needs,
                "questions": [q["id"] for q in questions],
                "source": page["body"],
                "structure": page["structure"],
                "facts": [
                    {
                        **f,
                        "rewrite_excerpt": mapping[f["id"]],
                        "url": page["structure"]["url"],
                    }
                    for f in page["facts"]
                ],
                "messages": row["request"]["messages"],
                "target": text,
                "versions": cfg["versions"],
                "attempt": row["id"],
                "review_attempt": review["id"],
                "auto": row["status"],
            }
        )
    # Even differently keyed pages/questions can yield identical teacher pairs.
    seen = defaultdict(set)
    for part, rows in output.items():
        for row in rows:
            seen[digest(row["messages"])].add(part)
    for part in SPLITS:
        kept = []
        for row in output[part]:
            if len(seen[digest(row["messages"])]) > 1:
                exclusions.append(
                    {"key": row["key"], "needs": row["needs"], "reason": "相同输入跨组"}
                )
            else:
                kept.append(row)
        output[part] = kept
    for part, rows in output.items():
        write_rows(work / (part + ".jsonl"), rows)
    write_rows(work / "excluded.jsonl", exclusions)
    coverage = {}
    for part in SPLITS:
        registered = {n for n in assignment if assignment[n] == part}
        covered = {n for r in output[part] for n in r["needs"]}
        coverage[part] = {
            "covered": sorted(covered),
            "missing": sorted(registered - covered),
        }
    counts = {
        s: {
            "accepted": sum(r["key"][2] == s for rows in output.values() for r in rows),
            "excluded": sum(e["key"][2] == s for e in exclusions),
            "returned": sum(
                r["task"][2] == s
                and (
                    r["status"] == "returned"
                    or (pipe.store.latest("review", r["id"]) or {}).get("status")
                    == "returned"
                )
                for r in pipe.store.records("rewrite")
            ),
        }
        for s in selected
    }
    return output, {
        "coverage": coverage,
        "by_switch": counts,
        "empty_mapping": sum(e["reason"] == "出处映射缺失" for e in exclusions),
    }


def prepare(path, config, work):
    reg = load((path.parent / config["experiment"]).resolve())
    source = (reg[0] / reg[1]["work"]).resolve()
    require(
        source != work and (source / "state.sqlite").is_file(), "请先完成材料给定实验"
    )
    with run_lock(source):
        store = Store(source, reg[-1])
        try:
            pipe = Pipeline(reg, store)
            stamp = one(source / "scored-state.jsonl")
            require(
                stamp["run"] == pipe.fingerprint
                and stamp["revision"] == store.material_revision(),
                "实验记录在评分后变化，请重新运行 score",
            )
            for name, expected in stamp["files"].items():
                require(
                    checksum(source / name) == expected, "实验表与评分时不符 " + name
                )
            summary = read_rows(source / "summary.jsonl")
            require(
                any(r["paired_cells"] for r in summary)
                and all(
                    not r["paired_cells"] or r["status"] != "待复核" for r in summary
                ),
                "材料给定主结果尚未完成复核",
            )
            given = {tuple(r["task"]): r["status"] for r in store.records("given")}
            for q, var, _, key in pipe.conditions("given"):
                if var and all(pipe.page(pid) for pid in q["candidates"]):
                    require(
                        given.get(tuple(key)) in ("ok", "failed"),
                        "材料给定仍有未完成的回答任务",
                    )
            identity = digest([config, stamp])
            if (work / "manifest.jsonl").exists():
                prior = one(work / "manifest.jsonl")
                require(
                    prior["identity"] == identity,
                    "训练登记或实验快照已变化，请另设工作目录",
                )
                verify(work, config)
                return prior
            rows, info = export_pairs(pipe, config, work)
            trials = []
            for sample in rows["train"] + rows["final"]:
                for qid in sample["questions"]:
                    q = pipe.questions[qid]
                    pages = [pipe.page(pid) for pid in q["candidates"]]
                    if not all(pages):
                        continue
                    for i in range(len(pages)):
                        order = pages.copy()
                        old = q["candidates"].index(q["target"])
                        order[old], order[i] = order[i], order[old]
                        trials.append(
                            {
                                "sample": sample["id"],
                                "qid": qid,
                                "question": q["text"],
                                "need": q["need"],
                                "named": q["named"],
                                "position": i + 1,
                                "pages": [
                                    {
                                        "title": p["structure"]["title"],
                                        "text": p["body"],
                                    }
                                    for p in order
                                ],
                            }
                        )
            for part in ("train", "final"):
                ids = {s["id"] for s in rows[part]}
                write_rows(
                    work / (part + "-conditions.jsonl"),
                    (t for t in trials if t["sample"] in ids),
                )
            manifest = {
                "identity": identity,
                "registration": digest(config),
                "source_run": reg[-1],
                "versions": pipe.cfg["versions"],
                "frequency": pipe.cfg.get("frequency"),
                "skill_seed": pipe.cfg["rewrite"].get("options", {}).get("seed"),
                "files": {
                    f: checksum(work / f)
                    for f in [
                        *(p + ".jsonl" for p in SPLITS),
                        "final-conditions.jsonl",
                        "train-conditions.jsonl",
                        "excluded.jsonl",
                    ]
                },
                **info,
            }
            write_rows(work / "manifest.jsonl", [manifest])
            return manifest
        finally:
            store.db.close()


def verify(work, config, files=None):
    manifest = one(work / "manifest.jsonl")
    require(manifest["registration"] == digest(config), "训练登记已变化")
    for name in manifest["files"] if files is None else files:
        require(
            checksum(work / name) == manifest["files"][name], "训练材料已变化 " + name
        )
    return manifest
