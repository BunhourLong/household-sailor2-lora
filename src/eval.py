import argparse
import json
from collections import Counter
from pathlib import Path

from etl import read_jsonl
from schema import REQUIRED_JSON_KEYS

# ==============================================================================
# BLIND FROZEN TEST EVALUATOR (Greedy decoding, per-bucket breakdown + errors)
# ==============================================================================


def score_prediction(raw_output: str, expected: dict) -> dict:
    try:
        pred = json.loads(raw_output.strip())
        valid_json = (
            isinstance(pred, dict)
            and set(pred) == REQUIRED_JSON_KEYS
            and isinstance(pred["reply"], str)
            and bool(pred["reply"].strip())
        )
    except json.JSONDecodeError:
        pred, valid_json = None, False

    action_ok = valid_json and pred["action"] == expected["action"]
    topic_ok = valid_json and pred["topic"] == expected["topic"]
    policy_ok = action_ok and pred["next_role"] == expected["next_role"]
    exact_ok = policy_ok and topic_ok

    if not valid_json:
        bucket = "invalid_json"
    elif not action_ok:
        bucket = "wrong_action"
    elif not policy_ok:
        bucket = "wrong_next_role"
    elif not topic_ok:
        bucket = "wrong_topic"
    else:
        bucket = "pass"
    return {
        "valid_json": valid_json,
        "action_ok": action_ok,
        "topic_ok": topic_ok,
        "policy_ok": policy_ok,
        "exact_ok": exact_ok,
        "bucket": bucket,
    }


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="sail/Sailor2-1B-Chat")
    p.add_argument("--adapter", default=None)
    p.add_argument("--test-file", default="data/processed/test.jsonl")
    p.add_argument("--out", default=None)
    args = p.parse_args()

    out_path = Path(args.out or ("runs/eval_lora.json" if args.adapter else "runs/eval_baseline.json"))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    rows = read_jsonl(Path(args.test_file))
    if any(set(json.loads(row["messages"][2]["content"])) != REQUIRED_JSON_KEYS for row in rows):
        p.error(f"{args.test_file} has labels without the 4 keys {sorted(REQUIRED_JSON_KEYS)}")

    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    device = "mps" if torch.backends.mps.is_available() else ("cuda" if torch.cuda.is_available() else "cpu")
    dtype = torch.bfloat16 if device in {"mps", "cuda"} else torch.float32
    label = f"{args.model} + {args.adapter}" if args.adapter else args.model
    print(f"Evaluating {label} on {len(rows)} blind frozen prompts ({device}, {dtype})...")

    tok = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForCausalLM.from_pretrained(args.model, dtype=dtype).to(device)
    if args.adapter:
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, args.adapter).to(device)
    model.eval()

    results = []
    for idx, row in enumerate(rows, 1):
        prompt_msgs = row["messages"][:2]
        expected = json.loads(row["messages"][2]["content"])
        prompt_text = tok.apply_chat_template(prompt_msgs, tokenize=False, add_generation_prompt=True)
        inputs = tok(prompt_text, return_tensors="pt").to(device)

        with torch.no_grad():
            out_ids = model.generate(
                **inputs,
                max_new_tokens=192,
                do_sample=False,
                pad_token_id=tok.pad_token_id,
                eos_token_id=tok.eos_token_id,
            )

        raw_reply = tok.decode(out_ids[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True).strip()
        grade = score_prediction(raw_reply, expected)
        results.append({"id": idx, "user": prompt_msgs[1]["content"], "expected": expected, "raw_output": raw_reply, **grade})
        mark = "PASS" if grade["exact_ok"] else grade["bucket"].upper()
        print(f"[{idx:02d}/{len(rows)}] {mark:15s} | {prompt_msgs[1]['content'][:60]}")

    n = len(results)
    valid_n = sum(r["valid_json"] for r in results)
    action_n = sum(r["action_ok"] for r in results)
    topic_n = sum(r["topic_ok"] for r in results)
    policy_n = sum(r["policy_ok"] for r in results)
    exact_n = sum(r["exact_ok"] for r in results)
    out_path.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")

    print(f"\n=== BLIND FROZEN TEST SCORECARD ({label}) ===")
    print(f"Valid strict JSON : {valid_n:2d}/{n} ({valid_n/n*100:5.1f}%)")
    print(f"Action Accuracy   : {action_n:2d}/{n} ({action_n/n*100:5.1f}%)")
    print(f"Topic Accuracy    : {topic_n:2d}/{n} ({topic_n/n*100:5.1f}%)")
    print(f"Exact Policy Match: {policy_n:2d}/{n} ({policy_n/n*100:5.1f}%)")
    print(f"Policy + Topic    : {exact_n:2d}/{n} ({exact_n/n*100:5.1f}%)")
    print("Failure buckets   :", dict(Counter(r["bucket"] for r in results if r["bucket"] != "pass")))
    print(f"Saved full log    : {out_path}\n")

    failures = [r for r in results if not r["exact_ok"]]
    if failures:
        print(f"=== First {min(10, len(failures))} Failures (Error Analysis) ===")
        for f in failures[:10]:
            print(f"\n#{f['id']} [{f['bucket']}] {f['user']}")
            print(f"  Expected: action={f['expected']['action']}, next_role={f['expected']['next_role']}, topic={f['expected']['topic']}")
            print(f"  Got raw : {f['raw_output'][:180]}")


if __name__ == "__main__":
    main()
