import json
import re
from pathlib import Path

import pytest

import schema

APP_SCHEMAS = Path(__file__).parents[2] / "household-approval-app/backend/app/schemas.py"


def test_topics_match_the_app():
    if not APP_SCHEMAS.exists():
        pytest.skip("household-approval-app is not next to this project")
    literal = re.search(r"^Topic = Literal\[(.*?)\]", APP_SCHEMAS.read_text(encoding="utf-8"), re.MULTILINE | re.DOTALL).group(1)
    assert set(re.findall(r'"(\w+)"', literal)) == schema.ALLOWED_TOPICS


def test_prompt_lists_every_key_and_topic():
    listed = re.search(r'"topic": "([^"]+)"', schema.SYSTEM_PROMPT).group(1).split("|")
    assert set(listed) == schema.ALLOWED_TOPICS
    assert all(f'"{key}":' in schema.SYSTEM_PROMPT for key in schema.REQUIRED_JSON_KEYS)


@pytest.mark.parametrize(
    ("args", "reason"),
    [
        (("child", "escalate", "mom", "school_absence"), "ok"),
        (("child", "deny", "none", "unsafe_item"), "ok"),
        (("mom", "approve", "none", "permission"), "ok"),
        (("mom", "escalate", "dad", "money_qr"), "ok"),
        (("dad", "deny", "none", "other"), "ok"),
        (("child", "approve", "none", "permission"), "policy_violation_child"),
        (("child", "deny", "none", "permission"), "policy_violation_child_deny_topic"),
        (("child", "deny", "none", "school_absence"), "ok"),
        (("mom", "approve", "dad", "permission"), "policy_violation_mom_final"),
        (("dad", "escalate", "mom", "other"), "policy_violation_dad"),
        (("admin", "approve", "none", "other"), "bad_role"),
        (("mom", "approve", "none", "NEEDS_REVIEW"), "bad_topic"),
        (("mom", "approve", "none", ""), "bad_topic"),
    ],
)
def test_validate_policy(args, reason):
    assert schema.validate_policy(*args) == (reason == "ok", reason)


def test_format_task_message_emits_the_four_keys():
    system, user, assistant = schema.format_task_message(
        role="child", text="សុំលុយ", action="escalate", next_role="mom", topic="other", reply="បានផ្ញើ"
    )["messages"]
    assert system["content"] == schema.SYSTEM_PROMPT
    assert user["content"] == "[role=child] សុំលុយ"
    assert "បានផ្ញើ" in assistant["content"]
    assert json.loads(assistant["content"]) == {
        "action": "escalate", "next_role": "mom", "topic": "other", "reply": "បានផ្ញើ",
    }


def test_clean_text_keeps_tags_whole():
    tagged = '[role=child] [attachment=valid_khqr amount=4.50 currency=USD merchant="A & B"] pay this'
    assert schema.clean_text(tagged) == tagged
    assert schema.clean_text("[attachment=valid_khqr account=012345678] hi") == "[attachment=valid_khqr account=PHONE] hi"


@pytest.mark.parametrize("phone", ["012 345 678", "012  345\n678", "+855 12 345 678", "+85512345678", "០១២ ៣៤៥ ៦៧៨"])
def test_clean_text_masks_phone_numbers(phone):
    assert schema.clean_text(f"call {phone} now") == "call [PHONE] now"
    assert schema.clean_text(f"លេខ{phone}ផង") == "លេខ[PHONE]ផង"  # Khmer puts no space around the number


@pytest.mark.parametrize("text", ["pay 15,000 riel", "pay 10,000,000 riel", "at 10:30 for $0.50"])
def test_clean_text_leaves_amounts_alone(text):
    assert schema.clean_text(text) == text
