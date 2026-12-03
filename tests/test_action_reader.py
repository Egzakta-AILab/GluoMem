import json

import pytest

from gluomem.context.action_reader import build_action_messages


def test_action_request_preserves_quotes_and_supplied_fields():
    text = 'old: "north"\r\n新: south\n'
    messages = build_action_messages(
        "Book a pickup", argument_names=["place", "time"], evidence=text
    )
    user = json.loads(messages[1]["content"])
    assert user["request"] == "Book a pickup\nJSON argument names: place, time."
    assert "".join(user["memory"]) == text
    assert messages[0]["role"] == "system"
    assert messages[1]["role"] == "user"


def test_action_request_handles_empty_memory_and_unusual_property_names():
    messages = build_action_messages("Check", argument_names=["currency, code"], evidence="")
    user = json.loads(messages[1]["content"])
    assert user == {"request": 'Check\nJSON argument names: ["currency, code"].', "memory": []}
    with pytest.raises(ValueError, match="4096"):
        build_action_messages("Check", argument_names=["code"], evidence="雪" * 1366)
    with pytest.raises(ValueError, match="unique"):
        build_action_messages("Check", argument_names=["code", "code"], evidence="")


def test_compact_action_request_carries_exact_caller_enum_values():
    request = build_action_messages(
        "Confirm the pickup",
        argument_names=["side"],
        evidence="",
        compact=True,
        argument_enums={"side": ["Upper", "lower"]},
    )
    assert json.loads(request[1]["content"])["allowed_values"] == {"side": ["Upper", "lower"]}
    with pytest.raises(ValueError, match="enum"):
        build_action_messages(
            "Confirm the pickup",
            argument_names=["side"],
            evidence="",
            compact=True,
            argument_enums={"address": ["Upper", "lower"]},
        )
