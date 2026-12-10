"""Pre-registered inference and position effects, clustered by need."""

from collections import defaultdict
from math import comb

from .metrics import average
from .registry import require
from .store import write_rows


def need_effects(rows, metric):
    groups = defaultdict(lambda: defaultdict(list))
    for row in rows:
        effect = row["delta"][metric]
        if effect is not None:
            groups[row["need"]][row["question"]].append(effect)
    return {
        need: average(average(values) for values in questions.values())
        for need, questions in groups.items()
    }


def sign_probability(values, direction):
    nonzero = [x for x in values if x != 0]
    n = len(nonzero)
    if not n:
        return None, 0
    positive = sum(x > 0 for x in nonzero)
    if direction == "increase":
        tail = n - positive
    elif direction == "decrease":
        tail = positive
    else:
        tail = min(positive, n - positive)
    p = sum(comb(n, i) for i in range(tail + 1)) / (2**n)
    return min(1, p * (2 if direction == "two-sided" else 1)), n


def tables(cells, cfg, out):
    positions = []
    groups = defaultdict(list)
    for r in cells:
        groups[
            (r["engine"], r["entry"], r["named"], r["switch"], r["position"])
        ].append(r)
    for (engine, entry, named, switch, pos), rows in groups.items():
        positions.append(
            {
                "engine": engine,
                "entry": entry,
                "named": named,
                "switch": switch,
                "position": pos,
                "delta": {
                    m: average(need_effects(rows, m).values())
                    for m in ("CS", "PAWS", "V")
                },
                "pairs": sum(x["paired"] for x in rows),
                "cells": len(rows),
            }
        )
    write_rows(out / "positions.jsonl", positions)
    tests = []
    for item in cfg.get("tests", []):
        metric, direction = item["metric"], item["direction"]
        require(
            metric in ("CS", "PAWS", "V")
            and direction in ("increase", "decrease", "two-sided"),
            "预登记检验的指标或方向无效",
        )
        rows = [
            r
            for r in cells
            if all(r[k] == item[k] for k in ("engine", "entry", "switch", "named"))
        ]
        effects = need_effects(rows, metric)
        probability, n = sign_probability(effects.values(), direction)
        tests.append(
            {
                **item,
                "method": "exact paired sign",
                "cluster": "need",
                "n_available": len(effects),
                "n_nonzero": n,
                "p": probability,
                "adjusted_p": None,
                "correction": cfg["correction"],
            }
        )
    if tests:
        require(
            cfg["correction"] in ("holm", "bonferroni", "none"), "该校正方法需另行实现"
        )
        ordered = sorted((r for r in tests if r["p"] is not None), key=lambda r: r["p"])
        previous = 0
        for index, row in enumerate(ordered):
            if cfg["correction"] == "holm":
                previous = max(previous, (len(tests) - index) * row["p"])
                value = previous
            elif cfg["correction"] == "bonferroni":
                value = len(tests) * row["p"]
            else:
                value = row["p"]
            row["adjusted_p"] = min(1, value)
    write_rows(out / "registered-tests.jsonl", tests)
