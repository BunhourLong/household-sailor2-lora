import argparse
import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

# ==============================================================================
# CLEAN BF16 MERGE & EXPORT (Never merge into 4-bit NF4!)
# ==============================================================================


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--base-model", default="sail/Sailor2-1B-Chat")
    p.add_argument("--adapter-dir", default="adapters/sailor2-1b-v1")
    p.add_argument("--out-dir", default="release/household-sailor2-1b-v1")
    args = p.parse_args()

    print(f"1. Reloading clean bf16 base on CPU: {args.base_model}")
    base = AutoModelForCausalLM.from_pretrained(args.base_model, dtype=torch.bfloat16, device_map="cpu")
    print(f"2. Merging LoRA adapter: {args.adapter_dir}")
    merged = PeftModel.from_pretrained(base, args.adapter_dir).merge_and_unload()
    print(f"3. Saving standalone model + tokenizer -> {args.out_dir}")
    merged.save_pretrained(args.out_dir, safe_serialization=True)
    AutoTokenizer.from_pretrained(args.base_model).save_pretrained(args.out_dir)
    print("DONE!")


if __name__ == "__main__":
    main()
