import argparse
import hashlib
import sqlite3
from pathlib import Path

from .pipeline import Pipeline
from .registry import load
from .report import report
from .store import Store, run_lock, write_rows

STAGES = (
    "questions",
    "capture",
    "clean",
    "rewrite",
    "check",
    "review",
    "given",
    "search",
    "score",
)


def execute(config, stage, retry=False):
    registration = load(Path(config))
    base, cfg = registration[:2]
    work = (base / cfg["work"]).resolve()
    with run_lock(work):
        store = Store(work, registration[-1])
        try:
            pipeline = Pipeline(registration, store, retry)
            steps = STAGES if stage == "run" else (stage,)
            for step in steps:
                if step in ("given", "search"):
                    pipeline.answers(step)
                elif step == "score":
                    report(pipeline)
                    store.export()
                    files = {}
                    for name in (
                        "summary.jsonl",
                        "returns.jsonl",
                        "answer-scores.jsonl",
                    ):
                        with (work / name).open("rb") as stream:
                            files[name] = hashlib.file_digest(
                                stream, "sha256"
                            ).hexdigest()
                    write_rows(
                        work / "scored-state.jsonl",
                        [
                            {
                                "run": pipeline.fingerprint,
                                "revision": store.material_revision(),
                                "files": files,
                            }
                        ],
                    )
                elif step == "questions":
                    pipeline.register()
                else:
                    getattr(pipeline, step)()
                if step not in ("score",):
                    write_rows(work / (step + ".jsonl"), store.records(step))
        finally:
            try:
                store.export()
            finally:
                store.db.close()
    return work


def main():
    parser = argparse.ArgumentParser(description="中文 GEO 实验流水线")
    parser.add_argument("stage", choices=(*STAGES, "run"))
    parser.add_argument(
        "--config", type=Path, required=True, help="填写后的运行登记 JSON"
    )
    parser.add_argument(
        "--retry", action="store_true", help="重试缺失或失败的任务，保留已有尝试"
    )
    args = parser.parse_args()
    try:
        work = execute(args.config, args.stage, args.retry)
    except (ValueError, KeyError, TypeError, OSError, sqlite3.Error) as exc:
        parser.exit(2, f"运行中止：{exc}\n")
    print(f"阶段 {args.stage} 已执行，产物与待办见 {work}")


if __name__ == "__main__":
    main()
