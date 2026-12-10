import json
import math
import re
from datetime import date, datetime
from pathlib import Path
from urllib.parse import urlparse

from .store import digest, read_rows

SPEC = Path(__file__).resolve().parents[1] / "01-现行规范" / "GEO-our-experiment.md"


def require(condition, message):
    if not condition:
        raise ValueError(message)


def http_url(url):
    parsed = urlparse(url)
    return (
        parsed.scheme in {"http", "https"}
        and bool(parsed.hostname)
        and not parsed.username
        and not parsed.password
    )


def unique(rows):
    result = {}
    for row in rows:
        key = row["id"]
        require(
            isinstance(key, str) and key.strip() and key not in result,
            f"无效或重复的 ID {key!r}",
        )
        result[key] = row
    return result


def load(path):
    base = path.resolve().parent
    cfg = json.loads(path.read_text(encoding="utf-8-sig"))
    spec = SPEC.read_text(encoding="utf-8")
    section = spec.split("### 4.1", 1)[1].split("### 4.2", 1)[0]
    switches = dict(re.findall(r"^\*\*([^。\n]+)。\*\* (.+)$", section, re.M))
    require(len(switches) == 8, "未能从实验规范第 4.1 节读取八个开关")
    switches["限定显式化"] = next(
        x for x in spec.splitlines() if x.startswith("八个开关之外")
    )
    constraints = next(x for x in spec.splitlines() if x.startswith("第一，不新增"))
    for k in ("question_count", "k", "repeats"):
        require(type(cfg[k]) is int and cfg[k] > 0, f"请填写正整数 {k}")
    for k in ("named_count", "unnamed_count"):
        require(type(cfg[k]) is int and cfg[k] >= 0, f"请登记 {k}")
    require(
        cfg["entity"] and cfg["intents"] and cfg["answers"],
        "请登记实体、意图和回答引擎",
    )
    require(
        cfg["objective"] in ("CS", "PAWS", "V") and cfg["correction"],
        "请预登记指标及校正方法",
    )
    require(
        cfg["protected_facts"]
        and set(cfg["protected_facts"]) <= {"adoption", "support"},
        "请登记不得下降的事实指标",
    )
    require(
        all(
            cfg["versions"].get(k)
            for k in ("questions", "pages", "entities", "skill", "engines")
        ),
        "请填写五个版本编号",
    )
    require(
        cfg["switches"]
        and len(set(cfg["switches"])) == len(cfg["switches"])
        and set(cfg["switches"]) <= switches.keys(),
        "改写开关无效或重复",
    )
    require(
        isinstance(cfg["review_fraction"], (int, float))
        and 0 <= cfg["review_fraction"] <= 1,
        "请登记 review_fraction，范围为 0 至 1",
    )
    start, end = map(date.fromisoformat, cfg["dates"])
    require(start <= end, "日期窗口无效")
    for p in [cfg["rewrite"], *cfg["answers"]]:
        require(
            all(
                p.get(k) is not None
                for k in (
                    "engine",
                    "entry",
                    "transport",
                    "temperature",
                    "top_p",
                    "max_tokens",
                    "thinking",
                )
            ),
            "请填写两侧完整引擎登记",
        )
        require(
            p["engine"] and p["entry"] and p["transport"] in {"manual", "http"},
            "引擎登记无效",
        )
        require(
            isinstance(p["temperature"], (float, int))
            and math.isfinite(p["temperature"])
            and 0 <= p["top_p"] <= 1
            and type(p["max_tokens"]) is int
            and p["max_tokens"] > 0,
            "解码参数无效",
        )
        if p["transport"] == "http":
            require(p.get("url_env"), "HTTP 入口需填写 url_env 环境变量名")
            require(
                p["thinking"] == "入口默认" or p.get("thinking_options"),
                "请登记实际控制思考模式的 thinking_options，或明确使用入口默认",
            )
            for options in (
                p.get("options", {}),
                p.get("thinking_options", {}),
                p.get("search_options", {}),
            ):
                require(
                    not re.search(
                        r'"(?:api[_-]?key|authorization|cookie|token|password|secret)"\s*:',
                        json.dumps(options),
                        re.I,
                    ),
                    "认证信息请通过环境变量提供",
                )
    require(
        len({(p["engine"], p["entry"]) for p in cfg["answers"]}) == len(cfg["answers"]),
        "回答入口重复",
    )
    questions = unique(read_rows(base / cfg["questions"]))
    pages = unique(read_rows(base / cfg["pages"]))
    credible = []
    splits = {}
    for q in questions.values():
        for k in (
            "text",
            "need",
            "intent",
            "source",
            "title",
            "collector",
            "target",
            "surface",
            "split",
        ):
            require(isinstance(q.get(k), str) and q[k].strip(), f"{q['id']} 缺 {k}")
        require(
            http_url(q["source"]) and q["intent"] in cfg["intents"],
            "问题来源或意图无效",
        )
        require(
            q["split"] in {"report", "development"}
            and splits.setdefault(q["need"], q["split"]) == q["split"],
            "需求分组冲突",
        )
        candidates = q["candidates"]
        require(
            len(set(candidates)) == len(candidates) == cfg["k"]
            and q["target"] in candidates
            and set(candidates) <= pages.keys(),
            "人工登记的候选不完整",
        )
        q["named"] = any(x and x in q["text"] for x in [cfg["entity"], *cfg["aliases"]])
        q.setdefault("interactions", None)
        if q.get("time"):
            datetime.fromisoformat(q["time"])
        if q.get("time") and q["split"] == "report":
            credible.append(q)
    require(
        len(credible) == cfg["question_count"]
        and sum(q["named"] for q in credible) == cfg["named_count"]
        and len(credible) - cfg["named_count"] == cfg["unnamed_count"],
        "可核时间的报告题数、点名数与登记值不一致",
    )
    for p in pages.values():
        require(
            http_url(p["url"]) and p["version"] and p["category"],
            "页面登记缺 URL、版本或类别",
        )
    if cfg.get("tests"):
        require(
            cfg["correction"] in ("holm", "bonferroni", "none"),
            "预登记校正方法暂不支持",
        )
        for test in cfg["tests"]:
            require(
                test["method"] == "exact paired sign"
                and test["switch"] in cfg["switches"]
                and test["metric"] in ("CS", "PAWS", "V")
                and type(test["named"]) is bool
                and test["direction"] in ("increase", "decrease", "two-sided")
                and any(
                    (p["engine"], p["entry"]) == (test["engine"], test["entry"])
                    for p in cfg["answers"]
                ),
                "请核对预登记检验的引擎、开关、指标、方向和方法",
            )
    freq = cfg.get("frequency")
    if freq is not None:
        needs = {q["need"] for q in credible}
        require(
            all(freq.get(k) for k in ("channel", "population", "window"))
            and isinstance(freq.get("missing"), list)
            and set(freq["weights"]).isdisjoint(freq["missing"])
            and set(freq["weights"]) | set(freq["missing"]) == needs
            and all(
                isinstance(v, (float, int)) and math.isfinite(v) and v >= 0
                for v in freq["weights"].values()
            ),
            "频率登记需要渠道、人群、时段、需求权重及未覆盖需求",
        )
    fingerprint = digest([cfg, questions, pages, spec])
    return base, cfg, questions, pages, constraints, switches, fingerprint
