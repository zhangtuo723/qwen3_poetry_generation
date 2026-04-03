from __future__ import annotations

import argparse
from pathlib import Path

import torch
from datasets import DatasetDict, load_dataset
from peft import LoraConfig, get_peft_model
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    DataCollatorForSeq2Seq,
    Trainer,
    TrainingArguments,
)


DEFAULT_MODEL = "Qwen/Qwen3-0.6B"
DEFAULT_DATASET = "HenryJJ/tangshi"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="LoRA fine-tuning for Qwen3 poetry generation")
    parser.add_argument("--model-name", default=DEFAULT_MODEL)
    parser.add_argument("--dataset-name", default=DEFAULT_DATASET)
    parser.add_argument("--output-dir", default="outputs/qwen3-tangshi-lora")
    parser.add_argument("--max-length", type=int, default=384)
    parser.add_argument("--num-train-epochs", type=float, default=8.0)
    parser.add_argument("--learning-rate", type=float, default=2e-4)
    parser.add_argument("--per-device-train-batch-size", type=int, default=2)
    parser.add_argument("--per-device-eval-batch-size", type=int, default=2)
    parser.add_argument("--gradient-accumulation-steps", type=int, default=8)
    parser.add_argument("--warmup-ratio", type=float, default=0.1)
    parser.add_argument("--eval-ratio", type=float, default=0.1)
    parser.add_argument("--logging-steps", type=int, default=5)
    parser.add_argument("--save-total-limit", type=int, default=2)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def build_prompt(instruction: str, input_text: str) -> str:
    prompt = f"### 指令\n{instruction.strip()}\n\n"
    if input_text.strip():
        prompt += f"### 输入\n{input_text.strip()}\n\n"
    prompt += "### 回答\n"
    return prompt


def select_dtype() -> torch.dtype:
    if torch.cuda.is_available():
        if torch.cuda.is_bf16_supported():
            return torch.bfloat16
        return torch.float16
    return torch.float32


def prepare_datasets(tokenizer: AutoTokenizer, dataset_name: str, max_length: int, eval_ratio: float) -> DatasetDict:
    dataset = load_dataset(dataset_name)
    train_split = dataset["train"]
    if eval_ratio > 0:
        dataset = train_split.train_test_split(test_size=eval_ratio, seed=42)
    else:
        dataset = DatasetDict({"train": train_split})

    def preprocess(example: dict) -> dict:
        prompt = build_prompt(example["instruction"], example["input"])
        answer = example["output"].strip() + tokenizer.eos_token

        prompt_ids = tokenizer(prompt, add_special_tokens=False)["input_ids"]
        answer_ids = tokenizer(answer, add_special_tokens=False)["input_ids"]

        input_ids = (prompt_ids + answer_ids)[:max_length]
        labels = ([-100] * len(prompt_ids) + answer_ids)[:max_length]
        attention_mask = [1] * len(input_ids)
        return {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "labels": labels,
        }

    columns = train_split.column_names
    processed = DatasetDict()
    processed["train"] = dataset["train"].map(
        preprocess,
        remove_columns=columns,
        desc="Tokenizing train split",
    )
    if "test" in dataset:
        processed["test"] = dataset["test"].map(
            preprocess,
            remove_columns=columns,
            desc="Tokenizing eval split",
        )
    return processed


def main() -> None:
    args = parse_args()
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    tokenizer = AutoTokenizer.from_pretrained(args.model_name, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"

    model = AutoModelForCausalLM.from_pretrained(
        args.model_name,
        torch_dtype=select_dtype(),
        trust_remote_code=True,
    )
    model.config.use_cache = False

    lora_config = LoraConfig(
        r=8,
        lora_alpha=16,
        lora_dropout=0.05,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
    )
    model = get_peft_model(model, lora_config)
    model.print_trainable_parameters()

    tokenized = prepare_datasets(tokenizer, args.dataset_name, args.max_length, args.eval_ratio)
    has_eval = "test" in tokenized

    training_args = TrainingArguments(
        output_dir=str(output_dir),
        learning_rate=args.learning_rate,
        num_train_epochs=args.num_train_epochs,
        per_device_train_batch_size=args.per_device_train_batch_size,
        per_device_eval_batch_size=args.per_device_eval_batch_size,
        gradient_accumulation_steps=args.gradient_accumulation_steps,
        warmup_ratio=args.warmup_ratio,
        logging_steps=args.logging_steps,
        save_total_limit=args.save_total_limit,
        eval_strategy="epoch" if has_eval else "no",
        save_strategy="epoch",
        report_to="none",
        remove_unused_columns=False,
        seed=args.seed,
        fp16=torch.cuda.is_available() and not torch.cuda.is_bf16_supported(),
        bf16=torch.cuda.is_available() and torch.cuda.is_bf16_supported(),
        gradient_checkpointing=torch.cuda.is_available(),
        load_best_model_at_end=has_eval,
        metric_for_best_model="eval_loss" if has_eval else None,
        greater_is_better=False if has_eval else None,
    )

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=tokenized["train"],
        eval_dataset=tokenized.get("test"),
        data_collator=DataCollatorForSeq2Seq(tokenizer=tokenizer, padding=True),
    )

    trainer.train()
    trainer.save_model()
    tokenizer.save_pretrained(output_dir)


if __name__ == "__main__":
    main()
