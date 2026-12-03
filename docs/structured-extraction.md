# Structured extraction policy

Structured-output controls are opt-in. Existing defaults remain `adapter="chat"`,
`canonicalize=False`, `schema_mode="auto"`, `schema_strict=False`,
`validation_retries=0`, and `output_field_limits={}`. Model selection, generation
budgets, and the frame, storage, provenance, privacy, and temporal algorithms are
unchanged.

With the `llm` extra installed, configure a declared JSON-schema transport:

```python
from gluomem.config.app_config import AppConfig, DspyConfig

cfg = AppConfig(
    dspy=DspyConfig(
        model="my-model",  # Required: a name registered in cfg.models.
        adapter="json",  # "baml" is also supported
        canonicalize=True,
        schema_mode="required",
        output_field_limits={"consolidate": {"decision.rationale": 8192}},
    )
)
```

Register `my-model` in `AppConfig.models` before using this example, or replace it
with a registered model name. There is no built-in selected generation model:
`dspy.model` is required, and task-level `model` values are optional explicit
overrides. The old `dspy.default_model` field has been removed.

- `canonicalize` normalizes unambiguous declared field names and string Literal
  values. It preserves free text, rationale text, and arbitrary mapping keys.
  Structured parsing rejects duplicate, unknown, ambiguous, and missing semantic
  Literal fields, including in required-schema mode with canonicalization disabled;
  defaults must not manufacture an absent consolidation action. Exact JSON fences
  and matching single-output envelopes are accepted, not surrounding prose.
- `schema_mode="required"` requires a model provider that explicitly advertises
  response-schema support and sends the native output schema. Open mappings and
  native nullability are retained. `schema_strict=True` additionally sets the wire
  strict flag and requires `schema_mode="required"`; it does not convert every
  nested object into an all-fields-required, closed-object dialect. Provider
  compatibility must be established separately.
- `validation_retries=1` permits one additional attempt on an adapter parse failure,
  using the same LM, original inputs, categorical validation feedback, and
  temperature zero. The default does not retry. Other transport/runtime failures
  do not trigger this validation retry. Validation retries and enabled DSPy Refine
  are mutually exclusive.
- `output_field_limits` maps task names to declared native-model field paths and
  positive integer maximum Unicode character counts. It requires the declared
  JSON/BAML schema transport. Unknown tasks/fields, Literal fields, nullable/union
  fields, arrays, open-map traversal, and top-level scalar outputs are rejected.
  Unrelated fields and their native defaults remain unchanged. Configuration
  validates primitive values and option compatibility without importing DSPy;
  task and field paths are resolved when constructing a DSPy extractor.

The configured bounds are carried by cloned native Pydantic model annotations,
so schema generation and parser validation use the same types. They are applied
once after building or loading JSON-state or compiled-program artifacts, preserving compiled
instructions and demonstrations. An empty policy leaves the original signature
unchanged. Consolidation rationale remains a returned field; accepted rationale
text is not truncated, rewritten, or removed.

Each extractor snapshots its configuration at construction. Changing the caller's
configuration does not mutate a running extractor; construct a new extractor to
activate a changed policy. Bounded tasks are prepared before any model call so
invalid field paths fail during construction, not halfway through ingestion.

Extraction failures use a categorical outer error, with the original exception
retained as its cause. Applications should avoid exposing chained exception
tracebacks to untrusted callers.

## Verbatim chat ingestion

Set `GLUOMEM_WRITE__SOURCE_FIRST=true` or `write.source_first=True` to retain each
user message in a `chat_turn` source event as a single verbatim episode. HTTP
`POST /v1/events` and the embedded client's `ingest_event` accept the existing
envelope. An explicitly supplied kind takes precedence over the episode default.
Episode retention follows `lifecycle.episode_ttl_days`.

This path skips claim extraction, semantic consolidation, and graph enrichment
for chat ingestion. It still prepares search indexes, scans the incoming text, and
records source provenance and exact quote offsets. Use the existing correction
and retraction operations to change or withdraw evidence. A correction can still
run graph enrichment when `write.cognify.enabled` is true.

For an assistant whose memory consists of user-stated preferences, plans, and
instructions, start with these settings in its existing configuration:

```yaml
write:
  source_first: true
  cognify:
    enabled: false
```

### User-confirmed standing preferences

When a user confirms the exact text of a standing preference, write that excerpt
as a separate host-authenticated `explicit_memory` event. Give the confirmation
its own event ID and source reference, and reuse the same envelope on retry.

```python
client.ingest_event(
    event_id=confirmation_id,
    source_ref=confirmation_source_ref,
    source_type="explicit_memory",
    kind="preference",
    pinned=True,
    content=confirmed_text,
)
```

The host supplies `confirmed_text` from the user's confirmation. Keep unrelated
parts of the original turn in the ordinary chat event. In source-first mode,
this confirmation goes through the write gate directly. If the content matches
an existing episode, it pins that frame and preserves its original expiration
deadline for use after revocation. The pin takes precedence over the deadline
while the frame has confirmed support.

Use `correct_memory` for a user-authorized update and `forget_memory` to
withdraw the memory and its versions. Use `retract_source` with the confirmation
source reference to withdraw only that source of support. If ordinary chat is
the original episode and all pin confirmations are retracted, the episode's
original deadline applies again. A standalone confirmation followed by ordinary
chat falls back to that chat's retention window when its pin support is
retracted. Independent durable evidence and manual pins retain their authority.
A correction records its own source of user support. Use `forget_memory` for
older shared frames whose independent and confirmation-based pins predate this
tracking.

For a current-state chat request, use the embedded client's
`client.recall_evidence(question, max_bytes=1536).rendered`. Omitting subject
and field hints lets the native hybrid retriever find related statements even
when a correction uses different words. Give the downstream model any tool
argument schema it needs. For explicit historical questions, use the retained
version lookup described below. User turns in this mode become episodes and
follow the configured episode retention window (90 days by default).

When the application has already selected a tool, it can build a single reader
request to fill its arguments. Supply the tool's actual property names and
evidence from the authorized scope. Validate the answer using the tool schema
before taking the action.

```python
from gluomem.context.action_reader import build_action_messages

evidence = client.recall_evidence(request, max_bytes=4096).rendered
messages = build_action_messages(
    request, argument_names=["courier", "destination"], evidence=evidence
)
```

For ordinary questions, pass the evidence to the application's usual short
reader. In testing, the action instructions returned null more often for known
values and reduced accuracy when transferred to general question answering.

## Source events that exceed the model output limit

Event ingestion first asks for claims from the whole event. When the event-claims
LM reports `finish_reason="length"`, ingestion discards that generation and
extracts from two ordered source slices. It prefers an intact message boundary
near the midpoint. Inside a long message or document it uses a sentence,
paragraph, or whitespace boundary. Each branch allows up to four splits.
An unsplittable source or a failed leaf raises an error before the event commits.
Each additional request consumes its own model budget. With usage tracking
enabled, reported token counts from discarded length-limited responses are also
included in the extractor's usage totals. The default task router recognizes
the native and LiteLLM chat finish reasons. A custom extractor or a compiled
program with its own LM must propagate `ExtractionLengthError` to trigger the
same recovery.

New provenance records can include `span_start` and `span_end` for a verified
quote. These are half-open Unicode code-point offsets into the original message
content or document, including its leading whitespace. For repeated quotes the
first aligned occurrence in the extracted slice is used. Older records can lack
offsets. An active citation can still be resolved if its verified quote has a
unique aligned match in the retained message.

## Reading sources and handling changes

Use `client.recall(query, include_sources=True)` to request a verified passage
for each returned claim when available. Each passage identifies the source
event and revision, the message, its role and optional participant, and the
observation time when known. The frame carries the event time. The lookup
checks scope, retention, revision, eligibility and the original text. Deletion
or ambiguity can leave a useful claim without a retrievable passage.
The agent's `memory_recall` tool accepts the same option. To include passages
in an automatic recall hook, set `"include_sources": true` in the hook input.

When passing several verified passages to a model, `render_source_context` can
put their shared field names in one header. It preserves passage order, quotes
and both clocks. Pass the verified sources from one authorized recall together.

```python
from gluomem.context.source_evidence import render_source_context

recall = client.recall(query, scope=scope, include_sources=True)
context = render_source_context(
    (source, hit.frame.event_time)
    for hit in recall.hits
    for source in hit.sources
)
```

`expand_source_context(context)`, from the same module, reconstructs the
standard passage rendering. The compact format is selected by UTF-8 byte
length. Actual token counts depend on the downstream model.

For a model that can cite packet-local IDs, render the native recall result
with `render_cited_recall`. The text carries the quote and known speaker and
time information. Keep the reference map with the response to resolve a
citation to its original frame, source revision, message and offsets.

```python
from gluomem.context.cited_evidence import render_cited_recall

recall = client.recall(query, scope=scope, include_sources=True)
packet = render_cited_recall(recall, max_bytes=1536)
context = packet.rendered
first_source = packet.references.get("E1")
```

The adapter keeps native recall order and skips whole rows that exceed the
budget. Citations are local to one packet. Run a new scoped recall to reflect
later corrections, source revisions or retractions. Pass `include_stored=True`
to include frame-only hits with an explicit stored-frame label. The
`render_cited_evidence` adapter also accepts an evidence selection and labels
superseded passages.

With the embedded client, recall passages under a UTF-8 byte budget and supply
a subject and the fields you need when you know them:

```python
selection = client.recall_evidence(
    "Where is the lab and who has the key?",
    subject="Aurora lab",
    fields=("location", "key holder"),
    max_bytes=1536,
    scope=scope,
)
context = selection.rendered
```

The result includes the selected source pointers and complete verified quotes.
The byte budget includes rendering metadata. Passages that do not fit are
skipped. Field matching uses wording in the passage or its frame as a ranking
signal. A subject hint requires the subject phrase in one of those texts.
An empty result means the lookup found no eligible passage that fit.

An active request without hints keeps the native hybrid ranking and abstention
behavior. It draws from the default ten recall hits and may use the configured
embedding or reranking provider. A subject, field, or history request uses a
bounded lexical source search without model calls. The active search checks
the latest 2,048 verified provenance entries in the scope and attempts witness
verification on up to 128 matching rows. Explicit `include_history=True` also
checks up to 128 recent eligible superseded provenance rows and labels retained
passages as superseded. Broad lookup can miss older or paraphrased evidence.
For a known frame lineage, use the frame-specific expansion below.

When a fact has changed over time, call
`client.correct_memory(frame_id, new_content, retain_history=True)`. Supply
`event_time` when the new effective date is known. Use
`client.expand_source(frame_id=current_id, include_history=True)` to read
verified passages supporting earlier versions. The result labels these passages
as superseded. They record what was previously stated. A direct correction
without this option erases the replaced source. Previously erased passages
cannot be reconstructed.

`client.forget_memory(old_id, version_only=True)` withdraws a superseded
version while keeping an independent replacement. A detected shared source or
literal repeat in the surviving version can prevent this narrower withdrawal.
Use the existing whole-chain operation when the request covers all versions.
Turn-level erasure preserves other independently bound messages when possible.
It cannot identify arbitrary restatements of the same detail elsewhere.

## Transient attempts and logging

Set `dspy.retry` independently of the required model selection:

```yaml
dspy:
  model: my-model  # Explicit registered model; no built-in selection.
  retry:
    max_attempts: 3
    initial_delay_seconds: 1
    max_delay_seconds: 30
```

`max_attempts` includes the initial extraction attempt; its default is **1**
(no automatic retry). Backoff doubles after each failure, capped by
`max_delay_seconds`. Valid provider `Retry-After` hints are honored within that
cap; a longer hint stops retrying rather than retrying too early. Backoff releases
the extraction concurrency slot. Each attempt uses the same model, inputs and
generation settings; failed attempts may still incur provider charges.

Only typed transient server, transport, timeout and rate-limit errors are retried.
Authentication, invalid requests, schema/parse failures and cancellation are not.
Multi-attempt transient retries cannot be combined with validation retries,
enabled DSPy Refine (including nested compiled Refine modules) or streaming extraction.
SDK-internal retries are disabled,
including DSPy LMs pinned in loaded programs, so they cannot multiply this policy.
The policy bounds extraction-task attempts, not individual requests inside an
arbitrary multi-predictor compiled program; external workload limits still apply.

Logger `gluomem.llm.retry` emits one `llm_attempt` event per completed attempt:
`operation_id`, task, attempt number, configured maximum, outcome, elapsed seconds,
safe error category, HTTP status when available, and scheduled retry delay.
Successful attempts are INFO; failed/retrying attempts are WARNING. No prompts,
responses, endpoints, credentials or arbitrary exception messages/tracebacks are
included. Missing HTTP status remains null, not an invented success/error code.
Attempt counts do not imply known token usage for failed requests.

The service/worker JSON logging includes these fields. Embedded applications can
call `gluomem.logging.configure_logging()` or attach their own structured handler
and durable log collector; the library does not silently create log files.

## Verification boundary

Authored unit and loopback SDK tests exercise schema transport, parsing, bounded
rationale, compiled artifacts, and error handling. They are not real-model quality
measurements or proof that a backend honors schema constraints during decoding.
A rationale `maxLength` limits the string value, not whitespace outside that
string, generation-token budgets, or backend termination. Benchmark completion and
codec quality require separate evidence.
