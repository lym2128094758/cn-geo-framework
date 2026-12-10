"""Optional local Hugging Face backend. Imports stay lazy for data-only commands."""

from pathlib import Path
from tempfile import TemporaryDirectory
from geo.registry import require
from .dataset import checksum


def tokens_for_pair(tokenizer, sample):
    prompt = tokenizer.apply_chat_template(
        sample["messages"], tokenize=True, add_generation_prompt=True
    )
    complete = tokenizer.apply_chat_template(
        sample["messages"] + [{"role": "assistant", "content": sample["target"]}],
        tokenize=True,
        add_generation_prompt=False,
    )
    require(
        complete[: len(prompt)] == prompt and len(complete) > len(prompt),
        "模型对话模板不能定位助手正文边界",
    )
    return complete, [-100] * len(prompt) + complete[len(prompt) :]


class LocalModel:
    def __init__(self, cfg, checkpoint=None, trainable=False):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.torch = torch
        self.cfg = cfg
        torch.manual_seed(cfg["seed"])
        base = cfg["base_model"]
        location = checkpoint or base
        self.tokenizer = AutoTokenizer.from_pretrained(location, local_files_only=True)
        require(
            self.tokenizer.chat_template and self.tokenizer.eos_token_id is not None,
            "基座须有对话模板和 EOS",
        )
        self.model = AutoModelForCausalLM.from_pretrained(
            base if cfg["adaptation"] == "lora" else location, local_files_only=True
        )
        if cfg["adaptation"] == "lora":
            from peft import LoraConfig, PeftModel, get_peft_model

            if checkpoint:
                self.model = PeftModel.from_pretrained(
                    self.model, checkpoint, is_trainable=trainable
                )
            else:
                self.model = get_peft_model(
                    self.model, LoraConfig(task_type="CAUSAL_LM", **cfg["lora"])
                )
        self.model.to(cfg["device"])
        self.model.eval()

    def sequence(self, ids):
        require(
            0 < len(ids) <= self.cfg["max_tokens"],
            "上下文超过登记长度；请重新登记长度，保留完整正文",
        )
        return self.torch.tensor([ids], device=self.cfg["device"])

    def loss(self, sample):
        ids, labels = tokens_for_pair(self.tokenizer, sample)
        return self.model(
            input_ids=self.sequence(ids), labels=self.sequence(labels)
        ).loss

    def optimizer(self, lr):
        return self.torch.optim.AdamW(
            (p for p in self.model.parameters() if p.requires_grad), lr=lr
        )

    def generate(self, sample, seed, *, sample_tokens=False):
        prompt = self.tokenizer.apply_chat_template(
            sample["messages"], tokenize=True, add_generation_prompt=True
        )
        x = self.sequence(prompt)
        room = self.cfg["max_tokens"] - len(prompt)
        require(room >= self.cfg["generation_tokens"], "生成长度超出登记上下文")
        self.model.eval()
        self.torch.manual_seed(seed)
        with self.torch.no_grad():
            sampling = (
                {"temperature": 1.0, "top_p": 1.0, "top_k": 0} if sample_tokens else {}
            )
            result = self.model.generate(
                input_ids=x,
                attention_mask=self.torch.ones_like(x),
                max_new_tokens=self.cfg["generation_tokens"],
                do_sample=sample_tokens,
                pad_token_id=self.tokenizer.eos_token_id,
                **sampling
            )
        action = result[0, len(prompt) :].tolist()
        return self.tokenizer.decode(action, skip_special_tokens=True), action

    def logprob(self, messages, action):
        prompt = self.tokenizer.apply_chat_template(
            messages, tokenize=True, add_generation_prompt=True
        )
        ids = self.sequence(prompt + action)
        logits = self.model(input_ids=ids).logits[:, len(prompt) - 1 : -1]
        log_probs = logits.log_softmax(dim=-1)
        return log_probs.gather(-1, ids[:, len(prompt) :].unsqueeze(-1)).mean()

    def save(self, folder):
        require(not folder.exists(), "该权重目录已存在")
        with TemporaryDirectory(dir=folder.parent) as temp:
            staging = Path(temp) / "checkpoint"
            self.model.save_pretrained(staging, safe_serialization=True)
            self.tokenizer.save_pretrained(staging)
            staging.rename(folder)
        return {p.name: checksum(p) for p in folder.iterdir() if p.is_file()}
