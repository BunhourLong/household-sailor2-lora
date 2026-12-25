import json
import sys
from collections import Counter

import pytest

import coverage
from coverage import gaps, is_reachable, language_bucket, skew_warnings


@pytest.mark.parametrize(
    ("text", "bucket"),
    [
        ("សុំលុយ $5", "km"),
        ("need $5", "en"),
        ("សុំ pizza", "mixed"),
        ("[attachment=valid_khqr currency=USD] សុំលុយ", "km"),  # the tag is not the user's language
    ],
)
def test_language_bucket(text, bucket):
    assert language_bucket(text) == bucket


def test_gaps_split_blind_from_thin():
    assert gaps([("a",), ("b",), ("c",)], Counter({("b",): 4, ("c",): 5}), 5) == ([("a",)], [("b",)])


def test_cells_the_policy_forbids_are_not_reachable():
    assert not is_reachable("child", "other", "approve")
    assert not is_reachable("child", "other", "deny")
    assert is_reachable("child", "unsafe_item", "deny")
    assert is_reachable("child", "school_absence", "deny")
    assert not is_reachable("dad", "other", "escalate")
    assert is_reachable("mom", "other", "escalate")


def test_skew_warning_only_above_sixty_percent():
    def rows(escalate, approve):
        return [{"role": "mom", "action": a} for a in ["escalate"] * escalate + ["approve"] * approve]

    assert skew_warnings(rows(6, 4)) == []
    [warning] = skew_warnings(rows(7, 3))
    assert "mom: escalate is 7/10" in warning


def test_main_reports_rows_without_a_topic(tmp_path, monkeypatch, capsys):
    base = {"role": "mom", "text": "yes", "action": "approve", "next_role": "none"}
    path = tmp_path / "rows.jsonl"
    path.write_text(json.dumps({**base, "topic": "permission"}) + "\n" + json.dumps(base) + "\n", encoding="utf-8")
    monkeypatch.setattr(sys, "argv", ["coverage.py", str(path), "--threshold", "2"])
    coverage.main()
    out = capsys.readouterr().out
    assert "2 rows, 1 without a valid topic" in out
    assert "63 cells, 62 blind, 1 thin" in out
    assert "44 cells, 43 blind, 1 thin" in out
    assert "THIN   mom / permission / approve = 1" in out
    assert "BLIND  child / money_qr / km" in out
    assert "mom: approve is 2/2" in out
