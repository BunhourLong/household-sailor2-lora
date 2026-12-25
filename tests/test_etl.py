import json
import random
import sys
from collections import Counter

import pytest

import etl
from etl import bucket, process_task_rows, read_jsonl, stratified_split
from schema import fingerprint, prompt_fingerprint


def row(text, role="mom", action="approve", next_role="none", topic="permission"):
    return {"role": role, "text": text, "action": action, "next_role": next_role, "topic": topic,
            "reply": "A long enough reply."}


def test_topic_is_required():
    rows = [row("valid row"), row("needs review", topic="NEEDS_REVIEW")]
    rows.append({k: v for k, v in row("no topic").items() if k != "topic"})
    kept, dropped = process_task_rows(rows, set())
    assert [r["text"] for r in kept] == ["valid row"] and dropped == {"bad_topic": 2}
    with pytest.raises(ValueError, match="bad_topic"):
        process_task_rows(rows, set(), strict=True)


@pytest.mark.parametrize("text", ["call 012  345 678 now", "a &amp;lt;b&amp;gt; c d"])
def test_leak_guard_hashes_like_the_test_set(text):
    [held_out], _ = process_task_rows([row(text)], set())
    test_hash = fingerprint(f"[role=mom] {held_out['text']}")
    assert test_hash == prompt_fingerprint("mom", text)
    assert process_task_rows([row(text)], {test_hash}) == ([], {"leaked_test": 1})


def test_split_is_stratified_by_role_topic_action():
    sizes = {("permission", "approve"): 50, ("permission", "deny"): 3, ("other", "approve"): 2, ("other", "deny"): 1}
    rows = [row(f"{t} {a} {i}", action=a, topic=t) for (t, a), n in sizes.items() for i in range(n)]
    train, evals = stratified_split(rows, 0.12, random.Random(42))
    assert Counter(map(bucket, evals)) == {
        ("mom", "permission", "approve"): 6, ("mom", "permission", "deny"): 1, ("mom", "other", "approve"): 1,
    }
    assert set(map(bucket, train)) == set(map(bucket, rows))  # no bucket is lost to eval
    assert sorted(r["text"] for r in train + evals) == sorted(r["text"] for r in rows)


def test_main_blocks_leaks_and_blends_replay(tmp_path, monkeypatch):
    raw, out = tmp_path / "raw", tmp_path / "out"
    etl.write_jsonl(raw / "test_raw.jsonl", [row("held out row")])
    etl.write_jsonl(raw / "train_seed.jsonl", [row("Held out ROW")] + [row(f"train row {i}") for i in range(100)])
    etl.write_jsonl(
        raw / "replay_seed.jsonl", [{"user": f"question {i}", "assistant": "A long answer."} for i in range(50)]
    )
    monkeypatch.setattr(sys, "argv", ["etl.py", "--raw-dir", str(raw), "--out-dir", str(out)])
    etl.main()

    test, train, evals = (read_jsonl(out / f"{name}.jsonl") for name in ("test", "train", "eval"))
    assert len(test) == 1 and len(evals) == 12
    tasks = [r for r in train if r["messages"][1]["content"].startswith("[role=")]
    assert len(tasks) == 88
    assert (len(train) - len(tasks)) / len(train) == pytest.approx(0.15, abs=0.01)
    assert not any("held out" in r["messages"][1]["content"].lower() for r in train + evals)
    for r in test + tasks + evals:
        assert set(json.loads(r["messages"][2]["content"])) == {"action", "next_role", "topic", "reply"}
