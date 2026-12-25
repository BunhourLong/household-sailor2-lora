import argparse
from collections import Counter
from pathlib import Path

from etl import process_task_rows, read_jsonl, write_jsonl
from schema import prompt_fingerprint

# ==============================================================================
# FLYWHEEL IMPORT — household-approval-app dataset export -> flat raw seed rows
# ==============================================================================


def convert(
    export_rows: list[dict], test_hashes: set[str], train_hashes: set[str], include_accepted: bool = False
) -> tuple[list[dict], Counter]:
    flat = []
    dropped: Counter[str] = Counter()
    # Parent corrections first, so a duplicate prompt keeps the correction and not the model's own answer.
    for row in sorted(export_rows, key=lambda r: r["label_source"] != "parent_override"):
        target = row["target"]
        if target is None:
            dropped["no_label"] += 1
        elif row["label_source"] != "parent_override" and not include_accepted:
            dropped["accepted_model"] += 1
        elif not target["reply"]:  # the parent changed the decision and wrote no new reply
            dropped["missing_reply"] += 1
        elif not target["topic"]:
            dropped["missing_topic"] += 1
        else:
            flat.append({"role": row["verified_role"], "text": row["raw_user_text"], **target})
    kept, invalid = process_task_rows(flat, forbidden_hashes=test_hashes, known_hashes=train_hashes)
    return kept, dropped + invalid


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("export", type=Path, help="flywheel-dataset.jsonl from GET /api/admin/dataset/export")
    p.add_argument("--raw-dir", type=Path, default=Path("data/raw"))
    p.add_argument("--out", type=Path, default=Path("data/raw/flywheel_seed.jsonl"))
    source = p.add_mutually_exclusive_group()
    source.add_argument(
        "--overrides-only", dest="include_accepted", action="store_false", help="parent corrections only (default)"
    )
    source.add_argument(
        "--include-accepted", action="store_true", help="also take model answers that no parent corrected"
    )
    p.set_defaults(include_accepted=False)
    args = p.parse_args()
    if args.out.exists():
        p.error(f"{args.out} already exists; move it away first")

    def hashes(name: str) -> set[str]:
        return {prompt_fingerprint(r["role"], r["text"]) for r in read_jsonl(args.raw_dir / name)}

    export_rows = read_jsonl(args.export)
    kept, dropped = convert(export_rows, hashes("test_raw.jsonl"), hashes("train_seed.jsonl"), args.include_accepted)
    print(f"{args.export}: {len(export_rows)} rows, kept {len(kept)}, dropped {len(export_rows) - len(kept)}")
    for reason, n in dropped.most_common():
        print(f"  {reason:28s} {n:4d}")
    if kept:
        write_jsonl(args.out, kept)
        print(f"Wrote {args.out}")


if __name__ == "__main__":
    main()
