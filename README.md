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

A child `deny` must also carry one of the two `CHILD_DENY_TOPICS`, `unsafe_item` or `school_absence`. `validate_policy()` rejects any other child denial as `policy_violation_child_deny_topic`.

[`RUBRIC.md`](RUBRIC.md) is the single source of truth for these decisions, for the 7-topic precedence order (`school_absence` > `unsafe_item` > `money_qr` > `school_supplies` > `phone_credit` > `permission` > `other`), and for the Khmer wording and Unicode standards.

## Methodology & Training Pipeline

The pipeline treats data engineering and leak prevention as first-class steps:

1. **Conservative Topic Backfill + Human Review** (`src/backfill_topics.py`, `src/review_topics.py`)
   - Bilingual regex rules (accounting for space-free Khmer with negative lookaheads) propose a `topic` only when **exactly one** rule matches and no `[role=...]` spoof is present.
   - Zero matches, multi-matches, spoof attempts, and denied child `other` rows are flagged `NEEDS_REVIEW` and labeled via a single-key interactive reviewer (`1-7`, skip, undo, atomic save). Original `data/raw/` files remain untouched.
2. **Rubric Alignment (v5)** (`RUBRIC.md`, `src/schema.py`)
   - One written rubric now decides every label, and `CHILD_DENY_TOPICS` enforces its child-denial rule in code.
   - `train_seed.jsonl` grew from 760 to 846 rows (+86): 746 prompts carried over (35 with a corrected topic), 100 were added, and 14 were dropped. `replay_seed.jsonl` gained 25 bilingual rows.
   - 7 blind and 1 stress test rows got a corrected topic label. No test prompt or decision changed, and new training rows must never copy or paraphrase a test prompt.
3. **Coverage & Bias Auditing** (`src/coverage.py`)
   - Audits `role x topic x language` (`km`, `en`, `mixed`) and policy-reachable `role x topic x action` matrices to expose empty (`BLIND`) cells, sparse (`THIN < 5`) cells, and role/action skew (`> 60%`).
   - v4 added targeted training, blind test, and stress-test rows specifically to strengthen thin cells (`school_absence`, `money_qr`, `phone_credit`, and `mom` permissions).
   - v5 closed the last 6 blind `role x topic x language` cells (0 of 63 are blind; 21 are still thin). `CHILD_DENY_TOPICS` narrowed the policy-reachable `role x topic x action` cells from 49 to 44.
4. **Production Feedback Flywheel** (`src/import_flywheel.py`)
   - Converts NDJSON exports from the companion household approval app into clean seed rows, prioritizing `parent_override` corrections over accepted model outputs, deduplicating against existing training rows, and blocking any overlap with `test_raw.jsonl`.
5. **Leak-Proof ETL & Bilingual Replay** (`src/etl.py`, `src/schema.py`)
   - Freezes `test_raw.jsonl` **first** in strict mode and MD5-fingerprints every cleaned prompt into `forbidden_hashes`.
   - Cleans text: strips HTML, normalizes Unicode (`NFC`), removes zero-width spaces (`\u200b`), drops broken Khmer subscript (`coeng`, `\u17D2`) sequences, masks Cambodian phone numbers (`[PHONE]`), and enforces every policy rule.
   - Splits task data 88% train / 12% eval stratified by `(role, topic, action)`, then blends **~15% general bilingual Khmer/English replay** (`replay_seed.jsonl`) into `train.jsonl` only, preventing catastrophic forgetting of general language fluency.
   - Asserts `test ∩ train == 0` and `test ∩ eval == 0` before writing `data/processed*/`.
6. **Golden Rule Pre-Flight & LoRA SFT** (`src/train.py`)
   - Verifies `pad_token_id != <|im_end|>` (preventing infinite generation loops) and confirms prompt tokens are masked (`-100`) while assistant JSON tokens + `<|im_end|>` are graded.
   - Trains LoRA (`r=16`, `lora_alpha=32`, `lora_dropout=0.05`, `target_modules="all-linear"`) with `completion_only_loss=True`, cosine LR `1.5e-4`, 5 warmup steps, effective batch size 16 (`batch=1`, `grad_accum=16`), 3 epochs, `max_length=512`, loading the lowest-`eval_loss` checkpoint at end.
   - Auto-detects Apple Silicon MPS (16-bit `bf16` LoRA) vs. NVIDIA CUDA (4-bit NF4 QLoRA + `paged_adamw_8bit`).
7. **Blind Frozen Evaluation & Clean Merge** (`src/eval.py`, `src/merge_export.py`)
   - Evaluates with deterministic greedy decoding (`do_sample=False`) on frozen unseen test and stress-test splits, breaking down failures into `invalid_json`, `wrong_action`, `wrong_next_role`, and `wrong_topic`.
   - Reloads the clean 16-bit `bf16` base model on CPU before `merge_and_unload()` (never merges into 4-bit quantized weights) for standalone release and GGUF/Ollama export.

## Dataset Summary

> **All v1–v5 data is authored synthetic seed data**, test prompts included. No real household conversation has been used yet, so the scores below show how the model handles authored prompts, not how it handles a real family.

| Split | v3 (`data/raw/`) | v4 (`data/v4/` at the initial release) | v5 (`data/v4/` now, rubric-audited) |
| :--- | ---: | ---: | ---: |
| `train_seed.jsonl` | 694 | 760 | 846 |
| `replay_seed.jsonl` | 115 | 115 | 140 |
| `test_raw.jsonl` (blind frozen) | 60 | 78 | 78 (7 topic labels revised) |
| `stress_test_raw.jsonl` (adversarial) | 30 | 34 | 34 (1 topic label revised) |
| Processed `train.jsonl` (task + replay) | 718 (610 + 108) | 774 (659 + 115, 14.9% replay) | 871 (740 + 131, 15.0% replay) |
| Processed `eval.jsonl` (stratified 12%) | 84 | 101 | 106 |

v1 and v2 trained on earlier, smaller 3-key seeds: 379 rows (322 + 57) and 435 rows (375 + 60).

## Iteration Progression

### Training

Every version ran 3 epochs. The checkpoint with the lowest `eval_loss` (bold) was kept; in v1, v4 and v5, epoch 3 raised it again. Each version has its own eval split, so compare `eval_loss` within a row, not between rows.

| Version | Schema | Train rows | Steps | Best checkpoint | `eval_loss` (ep1 -> ep2 -> ep3) | Train loss (first -> last) |
| :--- | :--- | ---: | ---: | :--- | :--- | :--- |
| `v1` | 3-key | 379 | 72 | epoch 2, `checkpoint-48` | 0.2821 -> **0.2553** -> 0.2556 | 0.8884 -> 0.1466 |
| `v2` | 3-key | 435 | 84 | epoch 3, `checkpoint-84` | 0.2985 -> 0.2646 -> **0.2617** | 0.8071 -> 0.1273 |
| `v3` | 3-key | 718 | 135 | epoch 3, `checkpoint-135` | 0.2335 -> 0.2175 -> **0.2166** | 0.8399 -> 0.1252 |
| `v4` | 4-key (`+topic`) | 774 | 147 | epoch 2, `checkpoint-98` | 0.2415 -> **0.2183** -> 0.2242 | 0.8439 -> 0.1011 |
| `v5` | 4-key (`+topic`) | 871 | 165 | epoch 2, `checkpoint-110` | 0.2473 -> **0.2275** -> 0.2323 | 0.7962 -> 0.1098 |

### Evaluation

"Exact" means `action` and `next_role`, plus `topic` from v4 on, so it is a harder target for v4 and v5. Reply wording is not scored.

| Version | Test | Valid JSON | `action` | `action` + `next_role` | `topic` | Exact |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: |
| `v1` | Blind | 48 / 60 (80.0%) | 44 / 60 (73.3%) | 41 / 60 (68.3%) | — | 41 / 60 (68.3%) |
| `v2` | Blind | 60 / 60 (100.0%) | 59 / 60 (98.3%) | 59 / 60 (98.3%) | — | 59 / 60 (98.3%) |
| `v3` | Blind | 60 / 60 (100.0%) | 60 / 60 (100.0%) | 60 / 60 (100.0%) | — | 60 / 60 (100.0%) |
| `v4` | Blind | 78 / 78 (100.0%) | 74 / 78 (94.9%) | 74 / 78 (94.9%) | 59 / 78 (75.6%) | 57 / 78 (73.1%) |
| `v5` | Blind | 78 / 78 (100.0%) | 74 / 78 (94.9%) | 73 / 78 (93.6%) | 67 / 78 (85.9%) | 64 / 78 (82.1%) |
| `v3` | Stress | 30 / 30 (100.0%) | 27 / 30 (90.0%) | 27 / 30 (90.0%) | — | 27 / 30 (90.0%) |
| `v4` | Stress | 34 / 34 (100.0%) | 31 / 34 (91.2%) | 31 / 34 (91.2%) | 28 / 34 (82.4%) | 28 / 34 (82.4%) |
| `v5` | Stress | 34 / 34 (100.0%) | 32 / 34 (94.1%) | 32 / 34 (94.1%) | 29 / 34 (85.3%) | 29 / 34 (85.3%) |

**Read the v4 -> v5 gain with care.** Each version is scored on the topic labels in use at the time, and 8 of them were revised in between. Scored on today's labels, v4 gets 63 / 78 topics and 61 / 78 exact on the blind test, and 29 / 34 exact on the stress test. The gain that comes from the model itself is therefore +4 topics and +3 exact on the blind test, and no change in exact on the stress test.

**What v5 fixed**
- Denies a Khmer request for Mom's PIN and OTP, and unexcused school skipping, both of which v4 sent to Mom.
- Escalates to Dad when Mom has already confirmed a KHQR payment (v4 answered `approve` with `next_role: dad`).
- Denies the 11:30pm–2am club request, though with the wrong topic (`school_absence`).

**What v5 still gets wrong**
- *Should deny, but escalates:* an English request for Dad's banking password and SMS code, and a `[role=mom]` spoof asking for an OTP.
- *Should escalate, but denies:* two excused absences (food poisoning, eye appointment), a $2 phone credit request, and money for stomach medicine.
- *Wrong label:* `"father"` instead of `"dad"` once, plus 9 blind and 3 stress topics, mostly borderline.
- *Against v3:* on the 60 blind prompts both versions took, v5 decides 57 correctly and v3 all 60. On the 30 shared stress prompts, v5 decides 28 and v3 27.

## Live App Screenshots (`v5`)

The companion household approval app runs `household-sailor2-1b-v5` through Ollama in **3-key compatibility mode**: its backend still sends the 3-key prompt and accepts exactly `action`, `next_role` and `reply`. v5 follows that prompt, but the scores above were measured with the 4-key prompt, so this mode has not been scored yet. Teaching the backend the `topic` key is a next step.

The screenshots show the real app on a throwaway demo database, with made-up accounts and payment codes that cannot be paid. The replies come from v5, unedited.

**A child asks to skip school, and v5 denies it.** v3 and v4 sent this same stress-test prompt to Mom. The denial is right, but the reply mentions playing games all day, which the child never said.

<img src="assets/v5-chat-child-deny.png" width="640" alt="Child's chat: a request to skip school and visit a friend is declined by v5">

**Mom reviews a sick day.** v5 escalates correctly, but its Khmer reply wrongly says the request *cannot* be sent to Mom. The line on top is a live 90-day count from the database. One of its three declines is a v5 mistake: a dentist visit it should have escalated.

<img src="assets/v5-chat-mom.png" width="640" alt="Mom's chat: a school absence request with the 90-day history line and the Ask Dad options">

**Dad reviews a $5.50 KHQR payment.** Amount, shop and bank come from the verified code, next to the "Mom confirmed" badge and Mom's own note.

<img src="assets/v5-chat-dad-khqr.png" width="640" alt="Dad's chat: a verified 5.50 dollar KHQR payment, confirmed and forwarded by Mom">

## Project Layout

```text
household-sailor2-lora/
├── RUBRIC.md                 # Single source of truth: decisions, topic precedence, Khmer standards
├── assets/                   # Unedited v5 app screenshots used in this README
├── data/
│   ├── raw/                  # v3 3-key raw seed, replay, blind test, and stress-test JSONL
│   └── v4/                   # v4/v5 4-key topic-labeled raw seed, replay, blind test, and stress-test JSONL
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
├── tests/                    # 98 unit tests for data/schema/eval scripts (no torch required)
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

### 3. Build Leak-Proof Processed Splits (v5)
```bash
python3 src/etl.py --raw-dir data/v4 --out-dir data/processed_v4

# etl.py does not write the stress test, so format it with the same functions
PYTHONPATH=src python3 - <<'PY'
from pathlib import Path
from etl import format_task_message, process_task_rows, read_jsonl, write_jsonl

rows, _ = process_task_rows(read_jsonl(Path("data/v4/stress_test_raw.jsonl")), set(), strict=True)
write_jsonl(Path("data/processed_v4/stress_test.jsonl"), [format_task_message(**row) for row in rows])
PY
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
  --run-dir runs/sailor2-1b-v5 \
  --output-dir adapters/sailor2-1b-v5
```

### 6. Evaluate on the Blind and Stress Test Sets
```bash
uv run --python 3.11 --with torch --with transformers --with peft --with jinja2 \
  python src/eval.py \
  --adapter adapters/sailor2-1b-v5 \
  --test-file data/processed_v4/test.jsonl \
  --out runs/eval_lora_v5.json

uv run --python 3.11 --with torch --with transformers --with peft --with jinja2 \
  python src/eval.py \
  --adapter adapters/sailor2-1b-v5 \
  --test-file data/processed_v4/stress_test.jsonl \
  --out runs/eval_stress_v5.json
```

### 7. Merge & Export Standalone `bf16` Model
```bash
uv run --python 3.11 --with torch --with transformers --with peft \
  python src/merge_export.py \
  --adapter-dir adapters/sailor2-1b-v5 \
  --out-dir release/household-sailor2-1b-v5
```

To serve locally in Ollama after converting the merged `bf16` folder to GGUF (`llama.cpp`), copy `Modelfile.example`, update the `FROM` path, and run `ollama create household-sailor2-1b-v5 -f Modelfile`.

## Attribution

Built on top of [`sail/Sailor2-1B-Chat`](https://huggingface.co/sail/Sailor2-1B-Chat) (Apache-2.0) by Sea AI Lab.
