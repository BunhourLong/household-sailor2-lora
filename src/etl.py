import argparse
import json
import random
from collections import Counter
from collections.abc import Iterable
from pathlib import Path

from schema import (
    BAD_COENG_RE,
    GENERAL_SYSTEM_PROMPT,
    clean_text,
    fingerprint,
    format_task_message,
    validate_policy,
)

# ==============================================================================
# PRODUCTION ETL PIPELINE — Extract raw JSONL -> Clean / Validate / Block Leaks
# -> Stratified train/eval split + ~15% general replay -> data/processed/*.jsonl
# ==============================================================================


def read_jsonl(path: Path) -> list[dict]:
    # Not splitlines(): it also splits on U+2028 and U+0085, which real user text can contain.
    with path.open(encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n", encoding="utf-8")


def process_task_rows(
    raw_rows: list[dict], forbidden_hashes: set[str], strict: bool = False, known_hashes: Iterable[str] = ()
) -> tuple[list[dict], Counter]:
    """Return clean flat rows (the keyword arguments of format_task_message) and the drop reasons."""
    seen, kept = set(known_hashes), []
    dropped: Counter[str] = Counter()
    for i, row in enumerate(raw_rows):
        role = clean_text(row.get("role", "")).lower()
        text = clean_text(row.get("text", ""))
        reply = clean_text(row.get("reply", ""))
        action = clean_text(row.get("action", "")).lower()
        next_role = clean_text(row.get("next_role", "")).lower()
        topic = clean_text(row.get("topic", "")).lower()

        ok, reason = validate_policy(role, action, next_role, topic)
        if not ok:
            if strict:
                raise ValueError(f"Row {i} failed policy check: {reason} ({row})")
            dropped[reason] += 1
            continue
        if len(text) < 5 or len(reply) < 10:
            dropped["too_short"] += 1
            continue
        if BAD_COENG_RE.search(text) or BAD_COENG_RE.search(reply):
            dropped["broken_khmer_coeng"] += 1
            continue

        h = fingerprint(f"[role={role}] {text}")  # already clean: a second clean_text could change it
        if h in forbidden_hashes:
            dropped["leaked_test"] += 1
            continue
        if h in seen:
            dropped["duplicate"] += 1
            continue
        seen.add(h)

        kept.append(
            {"role": role, "text": text, "action": action, "next_role": next_role, "topic": topic, "reply": reply}
        )
    return kept, dropped


def process_replay_rows(raw_rows: list[dict], forbidden_hashes: set[str]) -> tuple[list[dict], Counter]:
    seen, kept = set(), []
    dropped: Counter[str] = Counter()
    for row in raw_rows:
        user = clean_text(row.get("user", ""))
        assistant = clean_text(row.get("assistant", ""))
        if len(user) < 5 or len(assistant) < 10:
            dropped["too_short"] += 1
            continue
        if BAD_COENG_RE.search(user) or BAD_COENG_RE.search(assistant):
            dropped["broken_khmer_coeng"] += 1
            continue
        h = fingerprint(user)
        if h in forbidden_hashes or h in seen:
            dropped["duplicate_or_leak"] += 1
            continue
        seen.add(h)
        kept.append({
            "messages": [
                {"role": "system", "content": GENERAL_SYSTEM_PROMPT},
                {"role": "user", "content": user},
                {"role": "assistant", "content": assistant},
            ]
        })
    return kept, dropped


def bucket(row: dict) -> tuple[str, str, str]:
    return row["role"], row["topic"], row["action"]


def stratified_split(rows: list[dict], eval_ratio: float, rng: random.Random) -> tuple[list[dict], list[dict]]:
    """Split by (role, topic, action): every bucket reaches train, and every bucket of 2+ rows reaches eval."""
    buckets: dict[tuple[str, str, str], list[dict]] = {}
    for row in rows:
        buckets.setdefault(bucket(row), []).append(row)
    train, evals = [], []
    for key in sorted(buckets):
        members = buckets[key]
        rng.shuffle(members)
        n_eval = min(max(1, round(len(members) * eval_ratio)), len(members) - 1)
        evals.extend(members[:n_eval])
        train.extend(members[n_eval:])
    return train, evals


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--raw-dir", default="data/raw")
    p.add_argument("--out-dir", default="data/processed")
    p.add_argument("--eval-ratio", type=float, default=0.12)
    p.add_argument("--replay-ratio", type=float, default=0.15)
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()

    raw_dir, out_dir = Path(args.raw_dir), Path(args.out_dir)

    # 1. Process & FREEZE test set FIRST so its hashes block any leaks from train/replay!
    test_raw = read_jsonl(raw_dir / "test_raw.jsonl")
    test_rows, test_dropped = process_task_rows(test_raw, forbidden_hashes=set(), strict=True)
    test_items = [format_task_message(**row) for row in test_rows]
    test_hashes = {fingerprint(item["messages"][1]["content"]) for item in test_items}

    # 2. Process training pool (blocking any row matching frozen test_hashes)
    train_raw = read_jsonl(raw_dir / "train_seed.jsonl")
    task_rows, task_dropped = process_task_rows(train_raw, forbidden_hashes=test_hashes)

    # 3. Stratified split by (role, topic, action)
    rng = random.Random(args.seed)
    train_rows, eval_rows = stratified_split(task_rows, args.eval_ratio, rng)
    train_task = [format_task_message(**row) for row in train_rows]
    eval_task = [format_task_message(**row) for row in eval_rows]

    # 4. Blend general bilingual replay rows into train.jsonl (target ~15% of final train)
    replay_raw = read_jsonl(raw_dir / "replay_seed.jsonl")
    replay_clean, replay_dropped = process_replay_rows(replay_raw, forbidden_hashes=test_hashes)
    rng.shuffle(replay_clean)
    target_replay = round(len(train_task) * (args.replay_ratio / (1.0 - args.replay_ratio)))
    replay_used = replay_clean[:target_replay]

    train_all = train_task + replay_used
    rng.shuffle(train_all)
    rng.shuffle(eval_task)

    # Final zero-leak safety assertions
    train_hashes = {fingerprint(x["messages"][1]["content"]) for x in train_all}
    eval_hashes = {fingerprint(x["messages"][1]["content"]) for x in eval_task}
    assert not (test_hashes & train_hashes), "FATAL: test leak into train.jsonl!"
    assert not (test_hashes & eval_hashes), "FATAL: test leak into eval.jsonl!"

    write_jsonl(out_dir / "test.jsonl", test_items)
    write_jsonl(out_dir / "train.jsonl", train_all)
    write_jsonl(out_dir / "eval.jsonl", eval_task)

    print("=== PRODUCTION ETL AUDIT REPORT ===")
    print(f"Frozen test.jsonl : {len(test_items):3d} rows (raw={len(test_raw)}, dropped={dict(test_dropped)})")
    print(f"Train task rows   : {len(train_task):3d} rows | Eval task rows: {len(eval_task):2d} rows (raw={len(train_raw)}, dropped={dict(task_dropped)})")
    print(f"Replay blended    : {len(replay_used):3d} / {len(replay_clean)} available ({len(replay_used)/len(train_all)*100:.1f}% of train.jsonl, dropped={dict(replay_dropped)})")
    print(f"Final train.jsonl : {len(train_all):3d} total rows")
    print("Test bucket counts:", dict(Counter(map(bucket, test_rows))))
    print("Train bucket counts:", dict(Counter(map(bucket, task_rows))))
    print("ZERO-LEAK VERIFIED: test ∩ train = 0, test ∩ eval = 0")


if __name__ == "__main__":
    main()
