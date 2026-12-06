# GluoMem Studio — Agent Guide

Unwritten conventions for editing the Studio UI (`GluoMem/studio/src/`) and its BFF (`GluoMem/gluomem/studio/`). Read `src/types.ts` and `src/styles/studio.css` directly for data shapes and token values.

## Glossary (single source of truth)

Use these four nouns everywhere in user-facing copy and labels (`src/humanize.ts`):

- **Memory** — one stored item (`Rule`, `Decision`, `Fact`, `Playbook`, `Summary`, `Profile`, `Event`, `Correction`). Avoid "note", "statement", or "record".
- **Thread** — a conversation or workstream group (`gop_id` / `l1_session_ids`).
- **Topic** — a Knowledge Graph entity node or relation (`KgEntity` / `KgRelation`).
- **Source** — an originating chat, document, or tool output (`SourceEvent`).

## Progressive disclosure

- **Plain-English default:** Show humanized labels, verified source quotes, and active-voice controls (`Keep current`, `Edit & merge`, `Use incoming`, `Erase`, `Delete source`).
- **Developer internals:** Gate `I/P/B` codec marks, `gop_id` internals, `FTS5/Vector/RRF` scoring math, `IndexState`, and raw JSON behind the `Developer` toggle or collapsed disclosure panels.
- **One filtered workspace:** Keep `List`, `Timeline`, `Graph`, and `Sources` synchronized under `ExploreWorkspace`. Hide memory presets (`Active / Rules / Playbooks / All`) in views that ignore them (`Graph`, `Sources`).

## Typography and contrast

- **Scale:** Use only the five `rem` tokens in `src/styles/studio.css` (`--text-xs` 12px floor through `--text-lg` 20px) and `.text-xs` / `.text-sm` / `.text-base` utilities. Keep body prose within `.prose-measure` (`68ch`) and apply `.tabular` to counts, ranks, dates, and token metrics.
- **Offline fonts:** Self-host `@fontsource-variable/inter` and `@fontsource-variable/jetbrains-mono` via `src/main.tsx`. Keep Canvas 2D font strings aligned (`"Inter Variable", "Inter", system-ui, sans-serif`).
- **Contrast and dark optical tuning:** Keep `--text-tertiary` at WCAG AA (`>= 4.5:1`) across all surfaces in both themes, and preserve dark-mode `--body-lh` (`1.6`) and `--body-tracking` (`0.006em`).

## Interaction and security invariants

- **Honest states:** Render API failures with `.notice-bar.error` (`role="alert"`) and a Retry button when recoverable. Keep `.notice-bar.success` strictly for confirmed mutations.
- **Strict provenance:** Match `prov.source_event_id` directly against loaded source events; render `prov.verbatim_span` or `frame.display_text` when no matching event exists.
- **Destructive preflight:** Preview blast radius via `POST /studio-api/inspect/blast-radius` before erasing a memory, deleting a source, or replacing an active conflict target.
- **Accessible structure:** Place row actions as sibling `<button>` elements rather than nested clickables. Keep custom `<select>` controls visibly chevroned (`.scope-select`) and give SVG bars/nodes keyboard `role="button" tabIndex={0}` handlers.
- **Auth boundary:** Route all browser requests through loopback `/studio-api/*`. Attach `GLUOMEM_SERVICE_KEY` strictly server-side in `gluomem/studio/server.py`.
