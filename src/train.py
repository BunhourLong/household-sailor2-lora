import argparse
import json
from pathlib import Path
from transformers import AutoTokenizer

# ==============================================================================
# PRODUCTION SAILOR2 LORA / 4-BIT QLORA TRAINER
# Auto-detects hardware:
#   - Apple Silicon MPS (Mac 16 GB): clean 16-bit bf16 LoRA (Sailor2-1B-Chat)
#   - NVIDIA CUDA (RTX 5060 8 GB / Modal 24 GB): 4-bit NF4 QLoRA + paged_adamw_8bit
# ==============================================================================


def run_golden_rule_check(tok: AutoTokenizer, train_path: Path) -> None:
    eos_id = tok.convert_tokens_to_ids("<|im_end|>")
    assert tok.pad_token_id != eos_id, (
        f"STOP! pad_token_id ({tok.pad_token_id}) == <|im_end|> ({eos_id}) — infinite-loop bug!"
    )
    first_row = json.loads(train_path.read_text(encoding="utf-8").splitlines()[0])
    msgs = first_row["messages"]
    prompt_ids = tok.encode(tok.apply_chat_template(msgs[:-1], tokenize=False, add_generation_prompt=True), add_special_tokens=False)
    full_ids = tok.encode(tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=False), add_special_tokens=False)
    labels = [-100] * len(prompt_ids) + full_ids[len(prompt_ids):]
    labels = [-100 if tid == tok.pad_token_id else lbl for tid, lbl in zip(full_ids, labels)]

    graded = sum(x != -100 for x in labels)
    print("=== GOLDEN RULE PRE-FLIGHT (Row #1 of train.jsonl) ===")
    print(f"pad_token={tok.pad_token!r} ({tok.pad_token_id}) | eos_token={tok.eos_token!r} ({eos_id})")
    print(f"Total tokens: {len(full_ids)} | Masked (-100): {labels.count(-100)} | Graded: {graded}")
    for tid, lbl in list(zip(full_ids, labels))[-6:]:
        print(f"  {tok.decode([tid])!r:18s} | id={tid:6d} | label={lbl}")

    assert graded > 0, "STOP! Zero graded tokens!"
    assert eos_id in labels, "STOP! <|im_end|> was masked to -100!"
    print("GOLDEN RULE PASSED!\n")


def to_prompt_completion(row: dict) -> dict:
    msgs = row["messages"]
    return {"prompt": msgs[:-1], "completion": [msgs[-1]]}


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="sail/Sailor2-1B-Chat")
    p.add_argument("--train-file", default="data/processed/train.jsonl")
    p.add_argument("--eval-file", default="data/processed/eval.jsonl")
    p.add_argument("--run-dir", default="runs/sailor2-1b-v1")
    p.add_argument("--output-dir", default="adapters/sailor2-1b-v1")
    p.add_argument("--epochs", type=int, default=3)
    p.add_argument("--grad-accum", type=int, default=16)
    p.add_argument("--rank", type=int, default=16)
    p.add_argument("--lr", type=float, default=1.5e-4)
    p.add_argument("--check-only", action="store_true")
    args = p.parse_args()

    tok = AutoTokenizer.from_pretrained(args.model)
    run_golden_rule_check(tok, Path(args.train_file))
    if args.check_only:
        return

    import torch
    from datasets import load_dataset
    from peft import LoraConfig
    from transformers import AutoModelForCausalLM
    from trl import SFTConfig, SFTTrainer

    use_cuda = torch.cuda.is_available()
    use_mps = torch.backends.mps.is_available() and not use_cuda

    train_ds = load_dataset("json", data_files=args.train_file, split="train").map(
        to_prompt_completion, remove_columns=["messages"]
    )
    eval_ds = load_dataset("json", data_files=args.eval_file, split="train").map(
        to_prompt_completion, remove_columns=["messages"]
    )

    if use_cuda:
        from transformers import BitsAndBytesConfig
        print(f"Hardware: NVIDIA CUDA -> 4-bit NF4 QLoRA ({args.model})")
        bnb_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=torch.bfloat16,
        )
        model = AutoModelForCausalLM.from_pretrained(args.model, quantization_config=bnb_config, device_map="auto")
        optim_name = "paged_adamw_8bit"
    elif use_mps:
        print(f"Hardware: Apple Silicon MPS -> clean 16-bit bf16 LoRA ({args.model})")
        model = AutoModelForCausalLM.from_pretrained(args.model, dtype=torch.bfloat16).to("mps")
        optim_name = "adamw_torch"
    else:
        print(f"Hardware: CPU -> fp32 LoRA ({args.model})")
        model = AutoModelForCausalLM.from_pretrained(args.model, dtype=torch.float32)
        optim_name = "adamw_torch"

    model.config.use_cache = False

    lora_config = LoraConfig(
        r=args.rank,
        lora_alpha=args.rank * 2,
        lora_dropout=0.05,
        target_modules="all-linear",
        task_type="CAUSAL_LM",
    )
    sft_args = SFTConfig(
        output_dir=args.run_dir,
        num_train_epochs=args.epochs,
        per_device_train_batch_size=1,
        gradient_accumulation_steps=args.grad_accum,
        gradient_checkpointing=True,
        optim=optim_name,
        learning_rate=args.lr,
        lr_scheduler_type="cosine",
        warmup_steps=5,
        max_grad_norm=1.0,
        weight_decay=0.01,
        bf16=(use_cuda or use_mps),
        max_length=512,
        completion_only_loss=True,
        eval_strategy="epoch",
        save_strategy="epoch",
        load_best_model_at_end=True,
        metric_for_best_model="eval_loss",
        logging_steps=5,
        report_to="none",
    )

    trainer = SFTTrainer(
        model=model,
        processing_class=tok,
        train_dataset=train_ds,
        eval_dataset=eval_ds,
        peft_config=lora_config,
        args=sft_args,
    )
    trainer.model.print_trainable_parameters()
    trainer.train()
    trainer.save_model(args.output_dir)
    tok.save_pretrained(args.output_dir)
    print(f"\nDONE! Saved LoRA adapter -> {args.output_dir}")


if __name__ == "__main__":
    main()
