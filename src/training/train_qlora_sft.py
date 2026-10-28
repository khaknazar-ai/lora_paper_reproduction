from __future__ import annotations

import argparse
import json
import random
import time
from dataclasses import asdict, dataclass
from itertools import cycle
from pathlib import Path
from typing import Any

import torch
import yaml
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
from torch.nn.utils.rnn import pad_sequence
from torch.optim import AdamW
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    BitsAndBytesConfig,
    get_linear_schedule_with_warmup,
)


@dataclass(frozen=True)
class TrainReport:
    model_id: str
    output_dir: str
    train_examples_requested: int
    train_examples_used: int
    validation_examples_requested: int
    validation_examples_used: int
    max_seq_length: int
    max_steps: int
    gradient_accumulation_steps: int
    lora_r: int
    lora_alpha: int
    trainable_params: int
    total_params: int
    trainable_params_pct: float
    final_train_loss: float | None
    final_validation_loss: float | None
    elapsed_seconds: float
    peak_vram_gb: float | None
    notes: list[str]


class ChatSFTDataset(Dataset):
    def __init__(
        self,
        rows: list[dict[str, Any]],
        tokenizer: AutoTokenizer,
        max_seq_length: int,
    ) -> None:
        self.tokenizer = tokenizer
        self.max_seq_length = max_seq_length
        self.items = []
        self.filtered_count = 0

        for row in rows:
            item = self._tokenize_row(row)
            if item is None:
                self.filtered_count += 1
            else:
                self.items.append(item)

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, index: int) -> dict[str, torch.Tensor]:
        return self.items[index]

    def _tokenize_row(self, row: dict[str, Any]) -> dict[str, torch.Tensor] | None:
        messages = row["messages"]
        prompt_messages = messages[:-1]
        assistant_message = messages[-1]["content"]

        prompt_text = self.tokenizer.apply_chat_template(
            prompt_messages,
            tokenize=False,
            add_generation_prompt=True,
        )

        target_text = assistant_message
        if self.tokenizer.eos_token:
            target_text += self.tokenizer.eos_token

        full_text = prompt_text + target_text

        prompt_ids = self.tokenizer(
            prompt_text,
            add_special_tokens=False,
            truncation=True,
            max_length=self.max_seq_length,
        )["input_ids"]

        full_ids = self.tokenizer(
            full_text,
            add_special_tokens=False,
            truncation=True,
            max_length=self.max_seq_length,
        )["input_ids"]

        if len(full_ids) <= len(prompt_ids):
            return None

        labels = [-100] * len(prompt_ids) + full_ids[len(prompt_ids) :]

        if all(label == -100 for label in labels):
            return None

        return {
            "input_ids": torch.tensor(full_ids, dtype=torch.long),
            "labels": torch.tensor(labels, dtype=torch.long),
        }


class CausalLMCollator:
    def __init__(self, pad_token_id: int) -> None:
        self.pad_token_id = pad_token_id

    def __call__(self, features: list[dict[str, torch.Tensor]]) -> dict[str, torch.Tensor]:
        input_ids = pad_sequence(
            [feature["input_ids"] for feature in features],
            batch_first=True,
            padding_value=self.pad_token_id,
        )
        labels = pad_sequence(
            [feature["labels"] for feature in features],
            batch_first=True,
            padding_value=-100,
        )
        attention_mask = input_ids.ne(self.pad_token_id).long()

        return {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "labels": labels,
        }


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows = []

    with path.open("r", encoding="utf-8") as file:
        for line in file:
            line = line.strip()
            if line:
                rows.append(json.loads(line))

    return rows


def load_yaml(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as file:
        return yaml.safe_load(file)


def resolve_dtype(dtype_name: str) -> torch.dtype:
    if dtype_name == "float16":
        return torch.float16
    if dtype_name == "bfloat16":
        return torch.bfloat16
    if dtype_name == "float32":
        return torch.float32

    raise ValueError(f"Unsupported dtype: {dtype_name}")


def make_quantization_config(model_config: dict[str, Any]) -> BitsAndBytesConfig | None:
    if not bool(model_config.get("load_in_4bit", False)):
        return None

    return BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type=str(model_config.get("bnb_4bit_quant_type", "nf4")),
        bnb_4bit_use_double_quant=bool(
            model_config.get("bnb_4bit_use_double_quant", True)
        ),
        bnb_4bit_compute_dtype=resolve_dtype(
            str(model_config.get("bnb_4bit_compute_dtype", "float16"))
        ),
    )


def count_parameters(model: torch.nn.Module) -> tuple[int, int, float]:
    trainable = 0
    total = 0

    for parameter in model.parameters():
        parameter_count = parameter.numel()
        total += parameter_count
        if parameter.requires_grad:
            trainable += parameter_count

    trainable_pct = 100.0 * trainable / max(total, 1)
    return trainable, total, trainable_pct


def move_batch_to_device(
    batch: dict[str, torch.Tensor],
    device: torch.device,
) -> dict[str, torch.Tensor]:
    return {key: value.to(device) for key, value in batch.items()}


def get_model_device(model: torch.nn.Module) -> torch.device:
    return next(model.parameters()).device


def evaluate_loss(
    model: torch.nn.Module,
    dataloader: DataLoader,
    device: torch.device,
) -> float:
    model.eval()
    losses = []

    with torch.inference_mode():
        for batch in dataloader:
            batch = move_batch_to_device(batch, device)
            outputs = model(**batch)
            losses.append(float(outputs.loss.detach().cpu()))

    model.train()
    return sum(losses) / max(len(losses), 1)


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)

    with path.open("w", encoding="utf-8") as file:
        for row in rows:
            file.write(json.dumps(row, ensure_ascii=False) + "\n")


def train(config_path: Path) -> None:
    config = load_yaml(config_path)

    model_config = config["model"]
    data_config = config["data"]
    lora_config = config["lora"]
    train_config = config["training"]
    reporting_config = config["reporting"]

    seed = int(train_config["seed"])
    random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        torch.cuda.reset_peak_memory_stats()

    model_id = str(model_config["model_id"])
    output_dir = Path(model_config["output_dir"])
    report_path = Path(reporting_config["report_path"])
    log_path = Path(reporting_config["log_path"])

    train_rows = read_jsonl(Path(data_config["train_path"]))
    validation_rows = read_jsonl(Path(data_config["validation_path"]))

    max_train_examples = int(data_config["max_train_examples"])
    max_validation_examples = int(data_config["max_validation_examples"])
    max_seq_length = int(data_config["max_seq_length"])

    train_rows = train_rows[:max_train_examples]
    validation_rows = validation_rows[:max_validation_examples]

    print("=== QLORA SFT TRAINING ===")
    print(f"Model: {model_id}")
    print(f"Train rows requested: {len(train_rows)}")
    print(f"Validation rows requested: {len(validation_rows)}")
    print(f"Output dir: {output_dir}")
    print()

    tokenizer = AutoTokenizer.from_pretrained(
        model_id,
        trust_remote_code=bool(model_config.get("trust_remote_code", False)),
    )

    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    tokenizer.padding_side = "right"

    quantization_config = make_quantization_config(model_config)
    dtype = resolve_dtype(str(model_config.get("dtype", "float16")))

    model = AutoModelForCausalLM.from_pretrained(
        model_id,
        quantization_config=quantization_config,
        dtype=dtype,
        device_map=str(model_config.get("device_map", "auto")),
        trust_remote_code=bool(model_config.get("trust_remote_code", False)),
        low_cpu_mem_usage=True,
    )

    if hasattr(model.config, "use_cache"):
        model.config.use_cache = False

    gradient_checkpointing = bool(train_config.get("gradient_checkpointing", True))
    model = prepare_model_for_kbit_training(
        model,
        use_gradient_checkpointing=gradient_checkpointing,
    )

    peft_config = LoraConfig(
        r=int(lora_config["r"]),
        lora_alpha=int(lora_config["lora_alpha"]),
        lora_dropout=float(lora_config["lora_dropout"]),
        bias=str(lora_config["bias"]),
        task_type=str(lora_config["task_type"]),
        target_modules=list(lora_config["target_modules"]),
    )

    model = get_peft_model(model, peft_config)
    model.train()

    trainable_params, total_params, trainable_pct = count_parameters(model)

    print("Trainable parameters:")
    print(f"  trainable: {trainable_params:,}")
    print(f"  total: {total_params:,}")
    print(f"  pct: {trainable_pct:.4f}%")
    print()

    train_dataset = ChatSFTDataset(
        rows=train_rows,
        tokenizer=tokenizer,
        max_seq_length=max_seq_length,
    )
    validation_dataset = ChatSFTDataset(
        rows=validation_rows,
        tokenizer=tokenizer,
        max_seq_length=max_seq_length,
    )

    if len(train_dataset) == 0:
        raise ValueError("Training dataset is empty after tokenization/filtering.")

    if len(validation_dataset) == 0:
        raise ValueError("Validation dataset is empty after tokenization/filtering.")

    print(f"Train examples used: {len(train_dataset)}")
    print(f"Train examples filtered: {train_dataset.filtered_count}")
    print(f"Validation examples used: {len(validation_dataset)}")
    print(f"Validation examples filtered: {validation_dataset.filtered_count}")
    print()

    collator = CausalLMCollator(pad_token_id=tokenizer.pad_token_id)

    train_dataloader = DataLoader(
        train_dataset,
        batch_size=int(train_config["per_device_train_batch_size"]),
        shuffle=True,
        collate_fn=collator,
    )
    validation_dataloader = DataLoader(
        validation_dataset,
        batch_size=int(train_config["per_device_eval_batch_size"]),
        shuffle=False,
        collate_fn=collator,
    )

    max_steps = int(train_config["max_steps"])
    gradient_accumulation_steps = int(train_config["gradient_accumulation_steps"])
    learning_rate = float(train_config["learning_rate"])

    optimizer = AdamW(
        [parameter for parameter in model.parameters() if parameter.requires_grad],
        lr=learning_rate,
        weight_decay=float(train_config["weight_decay"]),
    )
    scheduler = get_linear_schedule_with_warmup(
        optimizer,
        num_warmup_steps=int(train_config["warmup_steps"]),
        num_training_steps=max_steps,
    )

    device = get_model_device(model)
    logging_steps = int(train_config["logging_steps"])
    eval_steps = int(train_config["eval_steps"])
    max_grad_norm = float(train_config["max_grad_norm"])

    logs = []
    final_train_loss = None
    final_validation_loss = None
    micro_step = 0
    optimizer_step = 0
    running_loss = 0.0

    start_time = time.perf_counter()
    model.zero_grad(set_to_none=True)

    progress = tqdm(total=max_steps, desc="Training optimizer steps")

    for batch in cycle(train_dataloader):
        micro_step += 1
        batch = move_batch_to_device(batch, device)

        outputs = model(**batch)
        loss = outputs.loss / gradient_accumulation_steps
        loss.backward()

        running_loss += float(loss.detach().cpu()) * gradient_accumulation_steps

        if micro_step % gradient_accumulation_steps != 0:
            continue

        torch.nn.utils.clip_grad_norm_(model.parameters(), max_grad_norm)
        optimizer.step()
        scheduler.step()
        optimizer.zero_grad(set_to_none=True)

        optimizer_step += 1
        progress.update(1)

        current_train_loss = running_loss / gradient_accumulation_steps
        final_train_loss = current_train_loss
        running_loss = 0.0

        log_row: dict[str, Any] = {
            "step": optimizer_step,
            "train_loss": current_train_loss,
            "learning_rate": scheduler.get_last_lr()[0],
        }

        if optimizer_step % eval_steps == 0:
            final_validation_loss = evaluate_loss(
                model=model,
                dataloader=validation_dataloader,
                device=device,
            )
            log_row["validation_loss"] = final_validation_loss

        logs.append(log_row)

        if optimizer_step % logging_steps == 0:
            print(json.dumps(log_row, ensure_ascii=False))

        if optimizer_step >= max_steps:
            break

    progress.close()

    elapsed_seconds = time.perf_counter() - start_time

    if final_validation_loss is None:
        final_validation_loss = evaluate_loss(
            model=model,
            dataloader=validation_dataloader,
            device=device,
        )

    if torch.cuda.is_available():
        peak_vram_gb = torch.cuda.max_memory_allocated() / 1024**3
    else:
        peak_vram_gb = None

    output_dir.mkdir(parents=True, exist_ok=True)

    if bool(train_config.get("save_final_adapter", True)):
        adapter_dir = output_dir / "adapter"
        adapter_dir.mkdir(parents=True, exist_ok=True)
        model.save_pretrained(adapter_dir)
        tokenizer.save_pretrained(adapter_dir)

    write_jsonl(log_path, logs)

    report = TrainReport(
        model_id=model_id,
        output_dir=str(output_dir),
        train_examples_requested=len(train_rows),
        train_examples_used=len(train_dataset),
        validation_examples_requested=len(validation_rows),
        validation_examples_used=len(validation_dataset),
        max_seq_length=max_seq_length,
        max_steps=max_steps,
        gradient_accumulation_steps=gradient_accumulation_steps,
        lora_r=int(lora_config["r"]),
        lora_alpha=int(lora_config["lora_alpha"]),
        trainable_params=trainable_params,
        total_params=total_params,
        trainable_params_pct=trainable_pct,
        final_train_loss=final_train_loss,
        final_validation_loss=final_validation_loss,
        elapsed_seconds=elapsed_seconds,
        peak_vram_gb=peak_vram_gb,
        notes=list(
            reporting_config.get(
                "notes",
                [
                    "Training run completed.",
                    "Interpretation depends on the experiment config.",
                ],
            )
        ),
    )

    report_path.parent.mkdir(parents=True, exist_ok=True)
    with report_path.open("w", encoding="utf-8") as file:
        json.dump(asdict(report), file, indent=2, ensure_ascii=False)

    print()
    print("=== TRAINING REPORT ===")
    for key, value in asdict(report).items():
        print(f"{key}: {value}")

    print()
    print(f"Saved adapter to: {output_dir / 'adapter'}")
    print(f"Saved report to: {report_path}")
    print(f"Saved logs to: {log_path}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train QLoRA SFT adapter.")
    parser.add_argument(
        "--config",
        type=Path,
        default=Path("configs/train_answer_only_qlora_smoke.yaml"),
        help="Path to QLoRA SFT training config.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    train(config_path=args.config)


if __name__ == "__main__":
    main()