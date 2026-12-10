import math
import random
from collections import Counter
from statistics import fmean

from geo.quality import quality
from geo.registry import require
from geo.store import digest, read_rows, write_rows
from .dataset import checksum, one, verify
from .model import LocalModel


def validate(cfg):
    require(
        all(cfg.get(k) for k in ("base_model", "parameter_scale", "device")),
        "请登记本地基座、参数规模和设备",
    )
    require(
        cfg["adaptation"] in ("full", "lora")
        and (cfg["adaptation"] != "lora" or cfg.get("lora")),
        "请登记微调方式与 LoRA 参数",
    )
    for field in ("epochs", "patience", "max_tokens", "generation_tokens"):
        require(type(cfg[field]) is int and cfg[field] > 0, "请登记正整数 " + field)
    require(
        cfg["generation_tokens"] < cfg["max_tokens"]
        and type(cfg["seed"]) is int
        and math.isfinite(cfg["learning_rate"])
        and cfg["learning_rate"] > 0,
        "学习率、种子或长度无效",
    )
    require(
        cfg["early_rule"] == "pass_rate_then_loss",
        "请选择已实现的早停规则 pass_rate_then_loss",
    )


def checkpoint(work, cfg, stage):
    record = one(work / (stage + "-checkpoint.jsonl"))
    require(record["registration"] == digest(cfg), "模型与登记不符")
    folder = work / record["directory"]
    require(
        record["id"] == digest(record["files"])
        and record["files"]
        and all(
            checksum(folder / name) == value for name, value in record["files"].items()
        ),
        "权重指纹不一致",
    )
    return folder, record


def fit(work, cfg):
    verify(work, cfg, ["train.jsonl", "early.jsonl"])
    validate(cfg)
    train, early = (read_rows(work / (p + ".jsonl")) for p in ("train", "early"))
    require(train and early, "监督微调需要训练和早停配对")
    if (work / "cold-checkpoint.jsonl").exists():
        return checkpoint(work, cfg, "cold")[1]
    # An interrupted unselected epoch stays isolated from the next invocation.
    import uuid

    job = work / ("cold-" + uuid.uuid4().hex)
    job.mkdir()
    model = LocalModel(cfg, trainable=True)
    optimizer = model.optimizer(cfg["learning_rate"])
    history = []
    best = None
    for epoch in range(1, cfg["epochs"] + 1):
        model.model.train()
        order = list(train)
        random.Random(cfg["seed"] + epoch).shuffle(order)
        for row in order:
            optimizer.zero_grad()
            loss = model.loss(row)
            require(model.torch.isfinite(loss).item(), "训练损失非有限")
            loss.backward()
            optimizer.step()
        statuses = Counter()
        losses = []
        model.model.eval()
        with model.torch.no_grad():
            for row in early:
                text, _ = model.generate(row, cfg["seed"])
                status, _ = quality(row["source"], text, row["key"][2])
                statuses[status] += 1
                losses.append(model.loss(row).item())
        mean_loss = fmean(losses)
        require(math.isfinite(mean_loss), "早停损失非有限")
        score = (statuses["ok"] / len(early), -mean_loss)
        history.append(
            {
                "epoch": epoch,
                "early_total": len(early),
                "auto": dict(statuses),
                "loss": mean_loss,
            }
        )
        write_rows(job / "early-history.jsonl", history)
        if best is None or score > best:
            folder = job / f"epoch-{epoch}"
            files = model.save(folder)
            selected = {
                "directory": str(folder.relative_to(work)),
                "id": digest(files),
                "files": files,
                "epoch": epoch,
                "registration": digest(cfg),
            }
            best = score
        elif epoch - selected["epoch"] >= cfg["patience"]:
            break
    write_rows(work / "cold-checkpoint.jsonl", [selected])
    return selected
