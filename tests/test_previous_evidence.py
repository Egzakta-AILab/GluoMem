from types import SimpleNamespace
from unittest.mock import Mock

from gluomem.context.previous_evidence import previous_evidence


def test_historical_lookup_requires_prior_intent_and_an_explicit_subject():
    client = Mock()
    assert previous_evidence(client, "Where do we meet?", subject="choir") == ""
    assert (
        previous_evidence(client, "Where did the choir meet before the change?", subject=None) == ""
    )
    client.recall_evidence.assert_not_called()


def test_historical_lookup_only_renders_prior_verified_passages():
    source = SimpleNamespace(
        event_id="source",
        revision=1,
        message_id="message",
        message_role="user",
        observed_at=None,
        participant_id=None,
        verbatim_span="The choir met at Brook Hall.",
    )
    client = Mock()
    client.recall_evidence.return_value = SimpleNamespace(
        candidates=[
            SimpleNamespace(historical=False),
            SimpleNamespace(historical=True, source=source, event_time="2025-01-01"),
        ]
    )
    request = "Where was the previous choir meeting?"
    result = previous_evidence(client, request, subject="choir", fields=["place"])
    assert result.startswith("Superseded historical evidence | Source")
    assert result.endswith('"The choir met at Brook Hall."\n')
    client.recall_evidence.assert_called_once_with(
        request,
        subject="choir",
        fields=["place"],
        include_history=True,
        max_bytes=4096,
        now_iso=None,
    )
