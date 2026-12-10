import importlib.util
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

import test_geo
from geo.store import digest, read_rows, write_rows
from geo_training.__main__ import execute
from geo_training.dataset import checksum, one
from geo_training.model import LocalModel, tokens_for_pair
from geo_training.reinforce import advantages


def vote(text, label, sources):
    return {
        "text": text,
        "votes": [{"label": label, "sources": sources} for _ in range(2)],
    }


def checked():
    return {
        "reviewers": ["复核甲", "复核乙"],
        "producer": "作者",
        "decision": "ok",
        "reason": "离线验收",
        "mapping": {"f": "保留回执"},
        "statements": [vote("保留回执", "充分", [1]), vote("公告", "部分", [1])],
    }


class Integration(unittest.TestCase):
    def setUp(self):
        self.fixture = test_geo.Workflow()
        self.fixture.setUp()
        self.addCleanup(self.fixture.doCleanups)
        fx = self.fixture
        run = json.loads(fx.path.read_text())
        run.update(
            question_count=4,
            named_count=4,
            unnamed_count=0,
            switches=["关键词强化", "流畅性"],
            review_fraction=1,
        )
        run["rewrite"]["options"] = {"seed": 17}
        fx.path.write_text(json.dumps(run), encoding="utf-8")
        original = read_rows(fx.base / "q.jsonl")[0]
        pages = read_rows(fx.base / "p.jsonl")
        questions = []
        for i, ch in enumerate("甲乙丙丁"):
            pid = "target" + ch
            filename = pid + ".html"
            (fx.base / filename).write_text(
                f"<title>{ch}类申请</title><p>{ch}类：{test_geo.BODY}</p>",
                encoding="utf-8",
            )
            pages.append(
                {
                    **pages[0],
                    "id": pid,
                    "url": "https://example.invalid/" + pid,
                    "html_file": filename,
                }
            )
            questions.append(
                {
                    **original,
                    "id": "q" + ch,
                    "need": ch,
                    "text": "甲校如何申请" + ch + "类？",
                    "target": pid,
                    "candidates": [pid, "p2" if i < 3 else "blocked"],
                }
            )
        pages.append({**pages[0], "id": "blocked", "paywall": True})
        write_rows(fx.base / "q.jsonl", questions)
        write_rows(fx.base / "p.jsonl", pages)
        self.cfg = json.loads(
            (test_geo.ROOT / "training.example.json").read_text(encoding="utf-8")
        )
        self.cfg.update(
            work="outputs/train",
            seed=17,
            metric="V",
            switches=run["switches"],
            needs=dict(zip("甲乙丙丁", ["train", "early", "final", "train"])),
            assessment={"engine": "验收入口", "entry": "人工", "repeats": 1},
        )
        self.path = fx.base / "training.json"
        self.work = fx.base / "outputs/train"
        self.save()

    def save(self):
        self.path.write_text(json.dumps(self.cfg), encoding="utf-8")

    def complete_experiment(self):
        fx = self.fixture
        fx.run_stage("run")
        fx.submit(
            "rewrite",
            lambda req: {
                "text": req["messages"][-1]["content"].split("洗净正文\n")[-1]
            },
        )
        fx.run_stage("run")
        write_rows(
            fx.work / "reviews.jsonl",
            [
                {**checked(), "rewrite_id": r["rewrite_id"]}
                for r in read_rows(fx.work / "review-requests.jsonl")
            ],
        )
        fx.run_stage("run")
        fx.submit("given", lambda req: {"text": "请核对材料。可以提交申请。【来源 1】"})
        fx.run_stage("run")
        write_rows(
            fx.work / "answer-reviews.jsonl",
            [
                {"answer_id": r["answer_id"], **self.fact_review(True)}
                for r in read_rows(fx.work / "answer-review-requests.jsonl")
            ],
        )
        fx.run_stage("score")

    @staticmethod
    def fact_review(good):
        return {
            "reviewers": ["甲", "乙"],
            "producer": "丙",
            "adopted": [],
            "statements": [
                {
                    **vote("请核对材料。", "建议", [1]),
                    "support": "full" if good else "partial",
                },
                {**vote("可以提交申请。", "陈述", [1]), "support": "full"},
            ],
        }

    def mock_checkpoint(self):
        # A fingerprint fixture stands in for a selected model; no model is fit.
        ckpt = self.work / "fixture"
        ckpt.mkdir()
        weight = ckpt / "fixture.txt"
        weight.write_text("checkpoint fixture")
        files = {weight.name: checksum(weight)}
        write_rows(
            self.work / "cold-checkpoint.jsonl",
            [
                {
                    "registration": digest(self.cfg),
                    "directory": ckpt.name,
                    "files": files,
                    "id": digest(files),
                }
            ],
        )
        samples = read_rows(self.work / "final.jsonl")
        write_rows(
            self.work / "cold-predictions.jsonl",
            [
                {"id": s["id"], "checkpoint": digest(files), "text": s["target"]}
                for s in samples
            ],
        )
        write_rows(
            self.work / "cold-generation.jsonl",
            [
                {
                    "checkpoint": digest(files),
                    "predictions": checksum(self.work / "cold-predictions.jsonl"),
                }
            ],
        )
        write_rows(
            self.work / "cold-rewrite-reviews.jsonl",
            [
                {"id": s["id"], "version": digest(s["target"]), **checked()}
                for s in samples
            ],
        )

    def test_empty_unfinished_and_closed_rl(self):
        with self.assertRaises(ValueError):
            execute("prepare", self.path)
        with self.assertRaisesRegex(ValueError, "单独登记"):
            from geo_training.reinforce import gate

            gate(self.work, self.cfg, {"enabled": False})
        self.fixture.run_stage("run")
        with self.assertRaisesRegex(ValueError, "未完成"):
            execute("prepare", self.path)

    def test_experiment_to_holdout_decision(self):
        self.complete_experiment()
        manifest = execute("prepare", self.path)
        self.assertEqual(manifest["coverage"]["train"]["covered"], ["丁", "甲"])
        train = read_rows(self.work / "train.jsonl")
        self.assertEqual(
            len(train), 4
        )  # A missing competitor does not discard single-page pairs.
        self.assertEqual(
            {s["needs"][0] for s in read_rows(self.work / "early.jsonl")}, {"乙"}
        )
        self.assertEqual(
            {s["needs"][0] for s in read_rows(self.work / "final.jsonl")}, {"丙"}
        )
        for s in train:
            self.assertEqual(
                "问题原文" in s["messages"][-1]["content"], s["key"][2] == "关键词强化"
            )
            self.assertTrue(s["facts"][0]["url"])
        self.mock_checkpoint()
        execute("plan", self.path)
        tasks = read_rows(self.work / "cold-requests.jsonl")
        self.assertEqual(len(tasks), 8)
        self.assertTrue(all(t["kind"] == "given" and t["need"] == "丙" for t in tasks))

        def answers(harm):
            return [
                {
                    "request_id": t["request_id"],
                    "seed": 17,
                    "engine": "验收入口",
                    "entry": "人工",
                    "observed_at": "2026-01-01T10:00:00+08:00",
                    "kind": "answer",
                    "text": f"请核对材料。可以提交申请。【来源 {t['condition'][2]}】",
                    "review": self.fact_review(not harm or t["arm"] == "skill"),
                }
                for t in tasks
            ]

        write_rows(self.work / "cold-answers.jsonl", answers(False)[:-1])
        self.assertEqual(execute("decide", self.path)["decision"], "待核验")
        write_rows(self.work / "cold-answers.jsonl", answers(False))
        self.assertEqual(execute("decide", self.path)["decision"], "采用")
        write_rows(self.work / "cold-answers.jsonl", answers(True))
        result = execute("decide", self.path)
        self.assertEqual(result["decision"], "退回")
        self.assertTrue(
            all(
                r["delta"]["V"] == 0 and r["delta"]["support"] < 0
                for r in result["effects"]
            )
        )
        with self.assertRaisesRegex(ValueError, "训练材料已变化"):
            (self.work / "train.jsonl").write_text("")
            execute("prepare", self.path)

    def test_versions_tuned_needs_and_shared_rewrite(self):
        fx = self.fixture
        qs = read_rows(fx.base / "q.jsonl")
        qs[2].update(target=qs[0]["target"], candidates=qs[0]["candidates"])
        write_rows(fx.base / "q.jsonl", qs)
        self.complete_experiment()
        self.cfg["skill_development_needs"] = ["丙"]
        self.save()
        with self.assertRaisesRegex(ValueError, "参与过技能调整"):
            execute("prepare", self.path)
        self.cfg["skill_development_needs"] = []
        self.save()
        execute("prepare", self.path)
        self.assertTrue(
            any(
                r["reason"] == "同一改写跨数据分组"
                for r in read_rows(self.work / "excluded.jsonl")
            )
        )
        self.assertEqual(
            [s["key"][2] for s in read_rows(self.work / "final.jsonl")], ["关键词强化"]
        )
        with (fx.work / "summary.jsonl").open("a") as stream:
            stream.write("\n")
        with self.assertRaisesRegex(ValueError, "实验表"):
            execute("prepare", self.path)

    def test_group_normalization(self):
        values = [
            {"result": v, "rule": v, "semantic": v, "passed": passed}
            for v, passed in [(0, True), (1, False)]
        ]
        self.assertEqual(advantages(values), [-3, 0])
        self.assertIsNone(advantages(values[:1]))
        values[0]["rule"] = 1
        self.assertIsNone(advantages(values))

    def test_early_stopping_uses_only_early_split(self):
        self.complete_experiment()
        self.cfg.update(
            base_model="local-fixture",
            parameter_scale="test",
            device="cpu",
            epochs=5,
            patience=1,
            max_tokens=256,
            generation_tokens=64,
            learning_rate=0.001,
            adaptation="full",
        )
        self.save()
        execute("prepare", self.path)
        fake = MagicMock()
        seen = []

        def generation(row, seed):
            seen.append(tuple(row["needs"]))
            return row["target"], []

        fake.generate.side_effect = generation
        fake.loss.return_value.item.return_value = 1

        def save(folder):
            folder.mkdir()
            p = folder / "fixture.txt"
            p.write_text("symbolic checkpoint")
            return {p.name: checksum(p)}

        fake.save.side_effect = save
        with patch("geo_training.cold.LocalModel", return_value=fake):
            record = execute("fit", self.path)
        self.assertEqual(record["epoch"], 1)
        self.assertEqual(len(seen), 4)
        self.assertEqual(set(seen), {("乙",)})
        self.assertFalse((self.work / "cold-predictions.jsonl").exists())

    def test_separately_registered_rl_zero_variance(self):
        self.complete_experiment()
        execute("prepare", self.path)
        self.mock_checkpoint()
        execute("plan", self.path)
        tasks = read_rows(self.work / "cold-requests.jsonl")
        write_rows(
            self.work / "cold-answers.jsonl",
            [
                {
                    "request_id": t["request_id"],
                    "engine": "验收入口",
                    "entry": "人工",
                    "seed": 17,
                    "observed_at": "2026-01-01T10:00:00+08:00",
                    "kind": "answer",
                    "text": "请核对材料。可以提交申请。",
                    "review": self.fact_review(True),
                }
                for t in tasks
            ],
        )
        result = execute("decide", self.path)
        self.assertEqual(result["decision"], "采用")
        rl = self.path.with_name("rl.json")
        rl.write_text(
            json.dumps(
                {
                    "enabled": True,
                    "cold_checkpoint": result["checkpoint"],
                    "metric": "CS",
                    "learning_rate": 0.001,
                    "candidates": 2,
                }
            )
        )
        fake = MagicMock()
        fake.generate.side_effect = lambda row, seed, sample_tokens: (
            row["target"],
            [1, 2],
        )
        with patch("geo_training.reinforce.LocalModel", return_value=fake):
            execute("rl-sample", self.path, rl_path=rl)
        candidates = read_rows(self.work / "rl-candidates.jsonl")
        self.assertEqual(len(candidates), 4)
        write_rows(
            self.work / "rl-candidate-reviews.jsonl",
            [
                {
                    **checked(),
                    "candidate": r["candidate"],
                    "rules": [True] * 6,
                    "semantics": [True] * 3,
                }
                for r in candidates
            ],
        )
        execute("rl-plan", self.path, rl_path=rl)
        tasks = read_rows(self.work / "rl-given-requests.jsonl")
        self.assertTrue(tasks and all(t["need"] == "甲" for t in tasks))
        write_rows(
            self.work / "rl-given-answers.jsonl",
            [
                {
                    "request_id": t["request_id"],
                    "engine": "验收入口",
                    "entry": "人工",
                    "seed": 17,
                    "kind": "answer",
                    "text": "已登记。",
                }
                for t in tasks
            ],
        )
        with patch(
            "geo_training.reinforce.LocalModel", side_effect=AssertionError("禁止更新")
        ), self.assertRaisesRegex(ValueError, "跳过"):
            execute("rl-update", self.path, rl_path=rl)
        self.assertTrue(
            all(g["skipped"] for g in read_rows(self.work / "rl-group-audit.jsonl"))
        )
        self.assertFalse((self.work / "rl-checkpoint.jsonl").exists())


@unittest.skipUnless(
    all(importlib.util.find_spec(x) for x in ("torch", "transformers", "peft")),
    "可选训练依赖未安装",
)
class Backend(unittest.TestCase):
    def test_forward_only_full_and_lora(self):
        import torch
        from transformers import GPT2Config, GPT2LMHeadModel, PreTrainedTokenizerFast
        from tokenizers import Tokenizer
        from tokenizers.models import WordLevel
        from tokenizers.pre_tokenizers import WhitespaceSplit

        with tempfile.TemporaryDirectory() as tmp, patch.object(
            torch.optim.AdamW, "step", side_effect=AssertionError("验收禁止更新权重")
        ):
            base = Path(tmp) / "tiny"
            vocab = {
                "<unk>": 0,
                "<eos>": 1,
                "system": 2,
                "user": 3,
                "assistant": 4,
                "问": 5,
                "答": 6,
            }
            tok = Tokenizer(WordLevel(vocab, unk_token="<unk>"))
            tok.pre_tokenizer = WhitespaceSplit()
            tokenizer = PreTrainedTokenizerFast(
                tokenizer_object=tok, unk_token="<unk>", eos_token="<eos>"
            )
            tokenizer.chat_template = (
                "{% for m in messages %}{{m.role + ' ' + m.content + ' ' + eos_token + ' '}}"
                "{% endfor %}{% if add_generation_prompt %}assistant {% endif %}"
            )
            tokenizer.save_pretrained(base)
            GPT2LMHeadModel(
                GPT2Config(
                    vocab_size=7,
                    n_positions=40,
                    n_embd=8,
                    n_head=1,
                    n_layer=1,
                    bos_token_id=1,
                    eos_token_id=1,
                )
            ).save_pretrained(base)
            row = {
                "messages": [
                    {"role": "system", "content": "问"},
                    {"role": "user", "content": "问"},
                ],
                "target": "答",
            }
            ids, labels = tokens_for_pair(tokenizer, row)
            self.assertEqual([x for x in labels if x != -100], [6, 1])
            for mode in ("lora", "full"):
                cfg = {
                    "seed": 5,
                    "base_model": str(base),
                    "adaptation": mode,
                    "device": "cpu",
                    "max_tokens": 40,
                    "generation_tokens": 2,
                    "lora": {"r": 2, "lora_alpha": 4, "target_modules": ["c_attn"]},
                }
                model = LocalModel(cfg, trainable=True)
                with torch.no_grad():
                    self.assertTrue(torch.isfinite(model.loss(row)))
                    _, actions = model.generate(row, 5)
                    self.assertTrue(
                        torch.isfinite(model.logprob(row["messages"], actions))
                    )
                    folder = Path(tmp) / mode
                    model.save(folder)
                    restored = LocalModel(cfg, folder)
                    self.assertAlmostEqual(
                        restored.loss(row).item(), model.loss(row).item(), places=5
                    )
