# Opt-in GEPA event writer

This profile loads a GEPA-derived `event_claims` prompt and the shipped `consolidate` prompt. It pins both documents by SHA-256, requires the configured artifacts, and selects OpenRouter's DeepSeek V4.1 Flash 1017 model. It is designed for source-event writing. Workflows that call other DSPy tasks need artifacts for those tasks too.

From the GluoMem repository, load the profile through the usual Python configuration entry point and pass the configuration to the embedded client.

```python
import json
from pathlib import Path

from gluomem.client.sdk import EmbeddedMemoryClient
from gluomem.config.app_config import load_config

profile = Path("artifacts/dspy-gepa-writer/profile.json")
cfg = load_config(overrides=json.loads(profile.read_text(encoding="utf-8")))
with EmbeddedMemoryClient.open("memory.mind", cfg=cfg) as memory:
    # Use memory.ingest_event(...) to write source events.
    ...
```

Set `OPENROUTER_API_KEY` in the deployment environment before running live extraction. Each live write can incur provider charges.
