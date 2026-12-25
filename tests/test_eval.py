import json
import sys

import pytest

import eval as evaluator
from eval import score_prediction

EXPECTED = {"action": "escalate", "next_role": "mom", "topic": "permission", "reply": "Sent to Mom."}


@pytest.mark.parametrize(
    ("change", "bucket"),
    [
        ({}, "pass"),
        ({"reply": "Other wording."}, "pass"),
        ({"topic": "other"}, "wrong_topic"),
        ({"next_role": "dad", "topic": "other"}, "wrong_next_role"),
        ({"action": "deny", "topic": "other"}, "wrong_action"),
        ({"extra": 1}, "invalid_json"),
        ({"reply": None}, "invalid_json"),
        ({"reply": " "}, "invalid_json"),
    ],
)
def test_buckets(change, bucket):
    grade = score_prediction(json.dumps(EXPECTED | change), EXPECTED)
    assert grade["bucket"] == bucket
    assert grade["exact_ok"] == (bucket == "pass")
    assert grade["policy_ok"] == (bucket in {"pass", "wrong_topic"})


def test_topic_is_scored_even_when_the_action_is_wrong():
    assert score_prediction(json.dumps(EXPECTED | {"action": "deny"}), EXPECTED)["topic_ok"]


@pytest.mark.parametrize("raw", ["not json", "[]", '{"action": "escalate", "next_role": "mom", "reply": "v3 answer"}'])
def test_invalid_output_scores_nothing(raw):
    assert score_prediction(raw, EXPECTED) == {
        "valid_json": False, "action_ok": False, "topic_ok": False, "policy_ok": False, "exact_ok": False,
        "bucket": "invalid_json",
    }


def test_main_refuses_a_three_key_test_file(tmp_path, monkeypatch, capsys):
    label = {k: v for k, v in EXPECTED.items() if k != "topic"}
    path = tmp_path / "old.jsonl"
    path.write_text(json.dumps({"messages": [{}, {}, {"content": json.dumps(label)}]}) + "\n", encoding="utf-8")
    monkeypatch.setattr(sys, "argv", ["eval.py", "--test-file", str(path), "--out", str(tmp_path / "out.json")])
    with pytest.raises(SystemExit):
        evaluator.main()
    assert "labels without the 4 keys" in capsys.readouterr().err
