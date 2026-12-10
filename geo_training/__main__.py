import argparse
import json
import sqlite3
from pathlib import Path

from geo.registry import require
from geo.store import digest, run_lock
from . import cold, evaluate, reinforce
from .dataset import prepare

COMMANDS = (
    "prepare",
    "fit",
    "predict",
    "plan",
    "decide",
    "rl-sample",
    "rl-plan",
    "rl-update",
)


def execute(command, path, stage="cold", rl_path=None):
    require(command in COMMANDS and stage in ("cold", "rl"), "无效训练命令")
    require(
        stage == "cold" or command in ("predict", "plan", "decide"),
        "--stage 仅用于最终评估命令",
    )
    path = Path(path).resolve()
    cfg = json.loads(path.read_text(encoding="utf-8-sig"))
    work = (path.parent / cfg["work"]).resolve()
    require(work != path.parent, "训练产物请放入独立工作目录")
    if cfg.get("base_model"):
        cfg["base_model"] = str((path.parent / cfg["base_model"]).resolve())
    require(
        type(cfg["seed"]) is int and cfg["metric"] in ("CS", "PAWS", "V"),
        "请预登记比较种子和指标",
    )
    with run_lock(work):
        if command == "prepare":
            return prepare(path, cfg, work)
        if command == "fit":
            return cold.fit(work, cfg)
        if command in ("predict", "plan", "decide"):
            if stage == "rl":
                require(rl_path, "请传入另行登记的 --rl-config")
                rl = json.loads(Path(rl_path).read_text(encoding="utf-8-sig"))
                reinforce.gate(work, cfg, rl)
                _, record = cold.checkpoint(work, cfg, "rl")
                require(record["rl_registration"] == digest(rl), "强化学习登记不匹配")
            if command == "decide":
                return evaluate.decide(work, cfg, stage)
            if command == "predict":
                evaluate.generate(work, cfg, stage)
            else:
                evaluate.plan(work, cfg, stage)
            return
        require(rl_path, "强化学习需要另行登记 --rl-config")
        rl = json.loads(Path(rl_path).read_text(encoding="utf-8-sig"))
        if command == "rl-sample":
            reinforce.sample(work, cfg, rl)
        elif command == "rl-plan":
            reinforce.plan(work, cfg, rl)
        elif command == "rl-update":
            return reinforce.update(work, cfg, rl)


def main():
    parser = argparse.ArgumentParser(description="中文 GEO 改写模型训练入口")
    parser.add_argument("command", choices=COMMANDS)
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument(
        "--stage", choices=("cold", "rl"), default="cold", help="最终评估的模型阶段"
    )
    parser.add_argument("--rl-config", type=Path)
    args = parser.parse_args()
    try:
        result = execute(args.command, args.config, args.stage, args.rl_config)
    except (
        ValueError,
        KeyError,
        TypeError,
        OSError,
        ImportError,
        sqlite3.Error,
    ) as exc:
        parser.exit(2, f"运行中止：{exc}\n")
    if result and "decision" in result:
        print(result["decision"])
    else:
        print("阶段已完成：" + args.command)


if __name__ == "__main__":
    main()
