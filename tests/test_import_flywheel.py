import json
import sys

import pytest

import import_flywheel
from import_flywheel import convert
from schema import prompt_fingerprint

REPLY = "Approved by Mom."


def export_row(text="you may go out", role="mom", source="parent_override", **target):
    """The fields of the app's FlywheelRowOut that the importer reads."""
    label = {"action": "approve", "next_role": "none", "topic": "permission", "reply": REPLY} | target
    return {"verified_role": role, "raw_user_text": text, "label_source": source, "target": label if source else None}


def test_maps_an_override_to_the_flat_format():
    kept, dropped = convert([export_row()], set(), set())
    assert kept == [
        {"role": "mom", "text": "you may go out", "action": "approve", "next_role": "none",
         "topic": "permission", "reply": REPLY}
    ]
    assert not dropped


def test_accepted_rows_are_opt_in_and_corrections_win():
    rows = [export_row(source="accepted_model", topic="other"), export_row()]
    kept, dropped = convert(rows, set(), set())
    assert [r["topic"] for r in kept] == ["permission"] and dropped == {"accepted_model": 1}
    kept, dropped = convert(rows, set(), set(), include_accepted=True)
    assert [r["topic"] for r in kept] == ["permission"] and dropped == {"duplicate": 1}


@pytest.mark.parametrize(
    ("row", "reason"),
    [
        (export_row(source=None), "no_label"),
        (export_row(reply=None), "missing_reply"),
        (export_row(topic=None), "missing_topic"),
        (export_row(topic="groceries"), "bad_topic"),
        (export_row(role="child"), "policy_violation_child"),
        (export_row(reply="ខុស\u17d2 broken reply"), "broken_khmer_coeng"),
    ],
)
def test_drop_reasons(row, reason):
    assert convert([row], set(), set()) == ([], {reason: 1})


def test_blocks_test_leaks_and_known_training_rows():
    row = export_row("  You may GO out ")  # the fingerprint ignores case and extra spaces
    known = {prompt_fingerprint("mom", "you may go out")}
    assert convert([row], known, set()) == ([], {"leaked_test": 1})
    assert convert([row], set(), known) == ([], {"duplicate": 1})


def test_main_with_untagged_raw_files(tmp_path, monkeypatch, capsys):
    def write(name, rows):
        (tmp_path / name).write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")

    write("test_raw.jsonl", [{"role": "mom", "text": "held out row"}])
    write("train_seed.jsonl", [{"role": "mom", "text": "already known"}])
    # U+2028 is legal inside a JSON string, and the app exports it unescaped.
    write("export.jsonl", [export_row(t) for t in ("held out row", "already known", "បាន\u2028ទៅលេង")])
    out = tmp_path / "out.jsonl"
    monkeypatch.setattr(
        sys, "argv", ["x", str(tmp_path / "export.jsonl"), "--raw-dir", str(tmp_path), "--out", str(out)]
    )
    import_flywheel.main()
    printed = capsys.readouterr().out
    assert "3 rows, kept 1, dropped 2" in printed and "leaked_test" in printed and "duplicate" in printed
    assert "បាន ទៅលេង" in out.read_text(encoding="utf-8")

    with pytest.raises(SystemExit):  # never overwrites
        import_flywheel.main()


@pytest.mark.parametrize(("flags", "kept"), [([], 1), (["--overrides-only"], 1), (["--include-accepted"], 2)])
def test_main_source_flags(tmp_path, monkeypatch, capsys, flags, kept):
    rows = [export_row("corrected row"), export_row("accepted row", source="accepted_model")]
    (tmp_path / "export.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    for name in ("test_raw.jsonl", "train_seed.jsonl"):
        (tmp_path / name).write_text("", encoding="utf-8")
    argv = ["x", str(tmp_path / "export.jsonl"), "--raw-dir", str(tmp_path), "--out", str(tmp_path / "out.jsonl")]
    monkeypatch.setattr(sys, "argv", argv + flags)
    import_flywheel.main()
    assert f"kept {kept}," in capsys.readouterr().out
