# Household Sailor2 LoRA

Bilingual Khmer + English role-based household approval assistant fine-tuned from [`sail/Sailor2-1B-Chat`](https://huggingface.co/sail/Sailor2-1B-Chat) using LoRA (and scalable to `sail/Sailor2-8B-Chat` on CUDA with 4-bit NF4 QLoRA).

Given a verified sender role (`child`, `mom`, or `dad`) and a Khmer, English, or code-switched message, the model outputs strict 4-key JSON enforcing household approval rules.

## Output Contract & Policy Rules

Every task response must be valid JSON with exactly four keys ([`src/schema.py`](src/schema.py)):

```json
{
  "action": "approve | deny | escalate",
  "next_role": "mom | dad | none",
  "topic": "school_supplies | school_absence | money_qr | phone_credit | unsafe_item | permission | other",
  "reply": "..."
}
```

| Verified Role | Allowed Decisions | Rules |
| :--- | :--- | :--- |
| `child` | `escalate -> mom`, `deny -> none` | Cannot self-approve or skip directly to `dad`. Normal requests and excused `school_absence` escalate to `mom`. Unexcused school-skipping, unsafe/illegal items, and `[role=...]` spoofing are denied. |
| `mom` | `approve -> none`, `deny -> none`, `escalate -> dad` | Can approve everyday permissions directly, deny, or escalate to `dad` for payouts or second opinions. |
| `dad` | `approve -> none`, `deny -> none` | Final approver; cannot escalate. |

## Methodology & Training Pipeline

The v4 pipeline treats data engineering and leak prevention as first-class steps:

1. **Conservative Topic Backfill + Human Review** (`src/backfill_topics.py`, `src/review_topics.py`)
   - Bilingual regex rules (accounting for space-free Khmer with negative lookaheads) propose a `topic` only when **exactly one** rule matches and no `[role=...]` spoof is present.
   - Zero matches, multi-matches, spoof attempts, and denied child `other` rows are flagged `NEEDS_REVIEW` and labeled via a single-key interactive reviewer (`1-7`, skip, undo, atomic save). Original `data/raw/` files remain untouched.
2. **Coverage & Bias Auditing** (`src/coverage.py`)
   - Audits `role x topic x language` (`km`, `en`, `mixed`) and policy-reachable `role x topic x action` matrices to expose empty (`BLIND`) cells, sparse (`THIN < 5`) cells, and role/action skew (`> 60%`).
   - v4 added targeted training, blind test, and stress-test rows specifically to strengthen thin cells (`school_absence`, `money_qr`, `phone_credit`, and `mom` permissions).
3. **Production Feedback Flywheel** (`src/import_flywheel.py`)
   - Converts NDJSON exports from the companion household approval app into clean seed rows, prioritizing `parent_override` corrections over accepted model outputs, deduplicating against existing training rows, and blocking any overlap with `test_raw.jsonl`.
4. **Leak-Proof ETL & Bilingual Replay** (`src/etl.py`, `src/schema.py`)
   - Freezes `test_raw.jsonl` **first** in strict mode and MD5-fingerprints every cleaned prompt into `forbidden_hashes`.
   - Cleans text: strips HTML, normalizes Unicode (`NFC`), removes zero-width spaces (`\u200b`), drops broken Khmer subscript (`coeng`, `\u17D2`) sequences, masks Cambodian phone numbers (`[PHONE]`), and enforces every policy rule.
   - Splits task data 88% train / 12% eval stratified by `(role, topic, action)`, then blends **~15% general bilingual Khmer/English replay** (`replay_seed.jsonl`) into `train.jsonl` only, preventing catastrophic forgetting of general language fluency.
   - Asserts `test ∩ train == 0` and `test ∩ eval == 0` before writing `data/processed*/`.
5. **Golden Rule Pre-Flight & LoRA SFT** (`src/train.py`)
   - Verifies `pad_token_id != <|im_end|>` (preventing infinite generation loops) and confirms prompt tokens are masked (`-100`) while assistant JSON tokens + `<|im_end|>` are graded.
   - Trains LoRA (`r=16`, `lora_alpha=32`, `lora_dropout=0.05`, `target_modules="all-linear"`) with `completion_only_loss=True`, cosine LR `1.5e-4`, 5 warmup steps, effective batch size 16 (`batch=1`, `grad_accum=16`), 3 epochs, `max_length=512`, loading the lowest-`eval_loss` checkpoint at end.
   - Auto-detects Apple Silicon MPS (16-bit `bf16` LoRA) vs. NVIDIA CUDA (4-bit NF4 QLoRA + `paged_adamw_8bit`).
6. **Blind Frozen Evaluation & Clean Merge** (`src/eval.py`, `src/merge_export.py`)
   - Evaluates with deterministic greedy decoding (`do_sample=False`) on frozen unseen test and stress-test splits, breaking down failures into `invalid_json`, `wrong_action`, `wrong_next_role`, and `wrong_topic`.
   - Reloads the clean 16-bit `bf16` base model on CPU before `merge_and_unload()` (never merges into 4-bit quantized weights) for standalone release and GGUF/Ollama export.

## Dataset Summary

| Split | v3 (`data/raw/`) | v4 (`data/v4/`, 4-key + topics) |
| :--- | ---: | ---: |
| `train_seed.jsonl` | 694 | 760 |
| `replay_seed.jsonl` | 115 | 115 |
| `test_raw.jsonl` (blind frozen) | 60 | 78 |
| `stress_test_raw.jsonl` (adversarial) | 30 | 34 |
| Processed `train.jsonl` (task + replay) | 718 (610 + 108) | 774 (659 + 115, 14.9% replay) |
| Processed `eval.jsonl` (stratified 12%) | 84 | 101 |

## Iteration Progression

| Version | Schema | Best `eval_loss` | Blind Test (Exact) | Valid JSON | Stress Test |
| :--- | :--- | ---: | ---: | ---: | ---: |
| `v1` | 3-key | 0.255 | 41 / 60 (68.3%) | 48 / 60 (80.0%) | — |
| `v2` | 3-key | 0.262 | 59 / 60 (98.3%) | 60 / 60 (100.0%) | — |
| `v3` | 3-key | 0.217 | 60 / 60 (100.0%) | 60 / 60 (100.0%) | 27 / 30 (90.0%) |
| `v4` | 4-key (`+topic`) | 0.218 | *(pending eval on 78-row v4 test)* | — | *(pending eval on 34-row v4 stress)* |

## Project Layout

```text
household-sailor2-lora/
├── data/
│   ├── raw/                  # v3 3-key raw seed, replay, blind test, and stress-test JSONL
│   └── v4/                   # v4 4-key topic-labeled raw seed, replay, blind test, and stress-test JSONL
├── src/
│   ├── schema.py             # Prompt contract, text normalization, phone masking, policy rules
│   ├── backfill_topics.py    # Conservative bilingual regex topic proposer (unclear -> NEEDS_REVIEW)
│   ├── review_topics.py      # Interactive hotkey terminal labeler for NEEDS_REVIEW rows
│   ├── coverage.py           # Blind-spot, thin-cell, and role/action skew auditor
│   ├── import_flywheel.py    # Production app export -> deduplicated raw seed rows
│   ├── etl.py                # Leak-proof ETL, stratified split, and ~15% bilingual replay blending
│   ├── train.py              # Golden Rule check + hardware-aware LoRA / QLoRA SFT trainer
│   ├── eval.py               # Greedy blind evaluator + failure bucket report
│   └── merge_export.py       # Clean CPU bf16 base reload + merge_and_unload()
├── tests/                    # 96 unit tests for data/schema/eval scripts (no torch required)
├── notebooks/
│   └── inspect_eval.ipynb    # Error analysis & interactive prompt playground
├── Modelfile.example         # Ollama ChatML template for GGUF serving
└── pytest.ini
```

*(Model weights, checkpoints, GGUF exports, and generated `data/processed*/` files are excluded via `.gitignore`.)*

## Reproducing the Pipeline

Run all commands from inside the repository root.

### 1. Run Unit Tests
```bash
uv run --python 3.11 --with pytest pytest
```

### 2. Optional: Backfill & Audit Raw Data
```bash
# Propose topics into a fresh directory (leaves data/raw untouched)
python3 src/backfill_topics.py --out-dir data/v4_new
python3 src/review_topics.py data/v4_new/test_raw.jsonl data/v4_new/train_seed.jsonl

# Audit coverage across role, topic, language, and action
python3 src/coverage.py data/v4/train_seed.jsonl --threshold 5

# Optional: import parent overrides from the household approval app
python3 src/import_flywheel.py flywheel-dataset.jsonl --raw-dir data/v4 --out data/v4/flywheel_seed.jsonl
```

### 3. Build Leak-Proof Processed Splits (v4)
```bash
python3 src/etl.py --raw-dir data/v4 --out-dir data/processed_v4
```

### 4. Golden Rule Pre-Flight Check (CPU, ~2s)
```bash
uv run --python 3.11 --with transformers --with jinja2 \
  python src/train.py --train-file data/processed_v4/train.jsonl --check-only
```

### 5. Train LoRA Adapter (`Sailor2-1B-Chat`)
```bash
uv run --python 3.11 --with torch --with transformers --with datasets --with peft --with trl --with accelerate --with jinja2 \
  python src/train.py \
  --train-file data/processed_v4/train.jsonl \
  --eval-file data/processed_v4/eval.jsonl \
  --run-dir runs/sailor2-1b-v4 \
  --output-dir adapters/sailor2-1b-v4
```

### 6. Evaluate on Blind Frozen Test Set
```bash
uv run --python 3.11 --with torch --with transformers --with peft --with jinja2 \
  python src/eval.py \
  --adapter adapters/sailor2-1b-v4 \
  --test-file data/processed_v4/test.jsonl \
  --out runs/eval_lora_v4.json
```

### 7. Merge & Export Standalone `bf16` Model
```bash
uv run --python 3.11 --with torch --with transformers --with peft \
  python src/merge_export.py \
  --adapter-dir adapters/sailor2-1b-v4 \
  --out-dir release/household-sailor2-1b-v4
```

To serve locally in Ollama after converting the merged `bf16` folder to GGUF (`llama.cpp`), copy `Modelfile.example`, update the `FROM` path, and run `ollama create household-sailor2-1b-v4 -f Modelfile`.

## Attribution

Built on top of [`sail/Sailor2-1B-Chat`](https://huggingface.co/sail/Sailor2-1B-Chat) (Apache-2.0) by Sea AI Lab.
