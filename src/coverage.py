import argparse
import re
from collections import Counter
from itertools import product
from pathlib import Path

from etl import read_jsonl
from schema import ALLOWED_ACTIONS, ALLOWED_NEXT_ROLES, ALLOWED_ROLES, ALLOWED_TOPICS, TAG_RE, validate_policy

# ==============================================================================
# COVERAGE & BIAS AUDIT — blind spots, thin cells and role/action skew in raw JSONL
# ==============================================================================

LANGUAGES = ("km", "en", "mixed")
MAX_ACTION_SHARE = 0.60


def language_bucket(text: str) -> str:
    text = TAG_RE.sub(" ", text)  # a machine tag is not the user's language
    if not re.search(r"[\u1780-\u17FF]", text):
        return "en"
    return "mixed" if re.search(r"[A-Za-z]", text) else "km"


def is_reachable(role: str, topic: str, action: str) -> bool:
    return any(validate_policy(role, action, next_role, topic)[0] for next_role in ALLOWED_NEXT_ROLES)


def gaps(cells: list[tuple], counts: Counter, threshold: int) -> tuple[list[tuple], list[tuple]]:
    """Return (blind spots, thin cells)."""
    return [c for c in cells if not counts[c]], [c for c in cells if 0 < counts[c] < threshold]


def skew_warnings(rows: list[dict]) -> list[str]:
    totals = Counter(r["role"] for r in rows)
    pairs = Counter((r["role"], r["action"]) for r in rows)
    return [
        f"{role}: {action} is {n}/{totals[role]} rows ({n / totals[role]:.0%} > {MAX_ACTION_SHARE:.0%})"
        for (role, action), n in sorted(pairs.items())
        if n / totals[role] > MAX_ACTION_SHARE
    ]


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("files", nargs="+", type=Path)
    p.add_argument("--threshold", type=int, default=5, help="cells with fewer rows are thin")
    args = p.parse_args()

    rows = [row for path in args.files for row in read_jsonl(path)]
    tagged = [r for r in rows if r.get("topic") in ALLOWED_TOPICS]
    print(f"=== COVERAGE AUDIT: {len(rows)} rows, {len(rows) - len(tagged)} without a valid topic (not in the matrices) ===")

    roles, topics, actions = sorted(ALLOWED_ROLES), sorted(ALLOWED_TOPICS), sorted(ALLOWED_ACTIONS)
    matrices = {
        "role x topic x language": (
            list(product(roles, topics, LANGUAGES)),
            Counter((r["role"], r["topic"], language_bucket(r["text"])) for r in tagged),
        ),
        # Cells the policy forbids (child approve, dad escalate) are empty by design, not blind spots.
        "role x topic x action": (
            [c for c in product(roles, topics, actions) if is_reachable(*c)],
            Counter((r["role"], r["topic"], r["action"]) for r in tagged),
        ),
    }
    for name, (cells, counts) in matrices.items():
        blind, thin = gaps(cells, counts, args.threshold)
        print(f"\n--- {name}: {len(cells)} cells, {len(blind)} blind, {len(thin)} thin (< {args.threshold}) ---")
        for cell in blind:
            print(f"  BLIND  {' / '.join(cell)}")
        for cell in thin:
            print(f"  THIN   {' / '.join(cell)} = {counts[cell]}")

    print("\n--- role/action balance ---")
    for line in skew_warnings(rows) or ["OK"]:
        print(f"  {line}")


if __name__ == "__main__":
    main()
