from pathlib import Path

from backfill_topics import NEEDS_REVIEW
from etl import read_jsonl, write_jsonl
from review_topics import TOPICS, review_file


def make_rows() -> list[dict]:
    return [
        {"role": "child", "action": "escalate", "next_role": "mom", "text": "buy notebook", "topic": "school_supplies"},
        {"role": "child", "action": "deny", "next_role": "none", "text": "first needs review", "topic": NEEDS_REVIEW},
        {"role": "mom", "action": "approve", "next_role": "none", "text": "second needs review", "topic": NEEDS_REVIEW},
        {"role": "dad", "action": "deny", "next_role": "none", "text": "third needs review", "topic": NEEDS_REVIEW},
    ]


def test_review_file_tags_atomically_and_keeps_valid_rows(tmp_path: Path):
    path = tmp_path / "sample.jsonl"
    write_jsonl(path, make_rows())
    # Tag #1 as money_qr (1), skip #2 (s), tag #3 as unsafe_item (7)
    keys = iter(["1", "s", "7"])
    labeled, remaining = review_file(path, get_key=lambda: next(keys))

    assert (labeled, remaining) == (2, 1)
    assert not path.with_suffix(path.suffix + ".tmp").exists()
    saved = read_jsonl(path)
    assert [r["topic"] for r in saved] == [
        "school_supplies",
        TOPICS[0],  # money_qr
        NEEDS_REVIEW,
        TOPICS[6],  # unsafe_item
    ]


def test_review_file_supports_undo_and_quit(tmp_path: Path):
    path = tmp_path / "sample.jsonl"
    write_jsonl(path, make_rows())
    # Tag #1 as other (2), undo it (u -> restores NEEDS_REVIEW), re-tag #1 as permission (3), quit on #2 (q)
    keys = iter(["2", "u", "3", "q"])
    labeled, remaining = review_file(path, get_key=lambda: next(keys))

    assert (labeled, remaining) == (1, 2)
    saved = read_jsonl(path)
    assert [r["topic"] for r in saved] == [
        "school_supplies",
        TOPICS[2],  # permission
        NEEDS_REVIEW,
        NEEDS_REVIEW,
    ]


def test_review_file_undo_at_start_and_empty_pending(tmp_path: Path):
    path = tmp_path / "sample.jsonl"
    write_jsonl(path, make_rows())
    keys = iter(["u", "q"])
    assert review_file(path, get_key=lambda: next(keys)) == (0, 3)

    clean = tmp_path / "clean.jsonl"
    write_jsonl(clean, [{"role": "child", "action": "escalate", "text": "ok", "topic": "other"}])
    assert review_file(clean, get_key=lambda: (_ for _ in ()).throw(AssertionError("should not read key"))) == (0, 0)
