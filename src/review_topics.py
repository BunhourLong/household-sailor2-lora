import argparse
import os
import sys
import termios
import tty
from pathlib import Path

from backfill_topics import NEEDS_REVIEW
from etl import read_jsonl, write_jsonl
from schema import ALLOWED_TOPICS

# ==============================================================================
# INTERACTIVE TOPIC REVIEWER — hotkey labeling for leftover NEEDS_REVIEW rows.
# Run: python3 src/review_topics.py data/v4/test_raw.jsonl data/v4/train_seed.jsonl
# ==============================================================================

TOPICS = tuple(sorted(ALLOWED_TOPICS))
MENU = "  ".join(f"{i}:{t}" for i, t in enumerate(TOPICS, 1))


def atomic_write_jsonl(path: Path, rows: list[dict]) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    write_jsonl(tmp, rows)
    os.replace(tmp, path)


def read_key() -> str:
    if not sys.stdin.isatty():
        return sys.stdin.readline().strip()[:1]
    fd = sys.stdin.fileno()
    old = termios.tcgetattr(fd)
    try:
        tty.setcbreak(fd)
        return sys.stdin.read(1)
    finally:
        termios.tcsetattr(fd, termios.TCSADRAIN, old)


def review_file(path: Path, get_key=read_key) -> tuple[int, int]:
    rows = read_jsonl(path)
    pending = [i for i, r in enumerate(rows) if r.get("topic") not in ALLOWED_TOPICS]
    history: list[int] = []
    pos = 0
    while 0 <= pos < len(pending):
        idx = pending[pos]
        row = rows[idx]
        nxt = row.get("next_role", "none")
        print(f"\n[{pos + 1}/{len(pending)}] {path}  {row.get('role')} | {row.get('action')} -> {nxt}")
        print(f"  text : {row.get('text', '')}")
        reply = row.get("reply", "")
        if reply:
            print(f"  reply: {reply[:140]}{'...' if len(reply) > 140 else ''}")
        print(f"  {MENU}\n  [1-7] tag  [s] skip  [u] undo  [q] quit > ", end="", flush=True)
        key = get_key().lower()
        print(key)
        if key == "q":
            break
        if key == "s":
            pos += 1
        elif key == "u":
            if history:
                pos = history.pop()
                rows[pending[pos]]["topic"] = NEEDS_REVIEW
                atomic_write_jsonl(path, rows)
        elif key in "1234567" and len(key) == 1:
            rows[idx]["topic"] = TOPICS[int(key) - 1]
            atomic_write_jsonl(path, rows)
            history.append(pos)
            pos += 1

    labeled = sum(1 for i in pending if rows[i].get("topic") in ALLOWED_TOPICS)
    remaining = len(pending) - labeled
    print(f"{path}: labeled {labeled}, remaining {remaining} {NEEDS_REVIEW}")
    return labeled, remaining


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("files", nargs="+", type=Path)
    args = p.parse_args()
    for path in args.files:
        review_file(path)


if __name__ == "__main__":
    main()
