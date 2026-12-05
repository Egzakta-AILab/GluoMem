-- gluomem SQLite schema.
-- Installed only for fresh files by the PRAGMA user_version gate.
-- The two vec0 virtual tables (memory_frames_vec, memory_frame_chunks_vec) are
-- created by SqliteBackend after loading this file because their float[<dim>]
-- column dimension is parameterized at runtime from config.

CREATE TABLE IF NOT EXISTS source_retractions (
    tenant_id TEXT NOT NULL,
    principal_id TEXT NOT NULL,
    namespace TEXT NOT NULL,
    source_ref TEXT NOT NULL,
    retracted_at TEXT NOT NULL,
    PRIMARY KEY (tenant_id, principal_id, namespace, source_ref)
);

CREATE TABLE IF NOT EXISTS meta (
    key   TEXT PRIMARY KEY,
    value TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS sessions (
    id           INTEGER PRIMARY KEY AUTOINCREMENT,
    tenant_id    TEXT NOT NULL DEFAULT 'local',
    principal_id TEXT NOT NULL DEFAULT 'default',
    namespace    TEXT NOT NULL DEFAULT 'personal',
    gop_id       TEXT NOT NULL,
    project_id   TEXT,
    status       TEXT DEFAULT 'active',
    started_at   TEXT DEFAULT (strftime('%Y-%m-%dT%H:%M:%S', 'now')),
    ended_at     TEXT,
    summary      TEXT,
    UNIQUE(tenant_id, principal_id, namespace, gop_id)
);

CREATE INDEX IF NOT EXISTS idx_sessions_scope_gop
    ON sessions(tenant_id, principal_id, namespace, gop_id);

CREATE TABLE IF NOT EXISTS memory_frames (
    id               INTEGER PRIMARY KEY AUTOINCREMENT,
    tenant_id        TEXT NOT NULL DEFAULT 'local',
    principal_id     TEXT NOT NULL DEFAULT 'default',
    namespace        TEXT NOT NULL DEFAULT 'personal',
    frame_type       TEXT NOT NULL CHECK(frame_type IN ('I','P','B')),
    gop_id           TEXT NOT NULL,
    t                INTEGER NOT NULL DEFAULT 0,
    base_frame_id    INTEGER REFERENCES memory_frames(id),
    content          TEXT NOT NULL,
    folded_content   TEXT NOT NULL DEFAULT '',
    kind             TEXT NOT NULL DEFAULT 'fact'
        CHECK(kind IN ('fact','profile','preference','decision','procedure','episode','correction','summary')),
    status           TEXT NOT NULL DEFAULT 'active'
        CHECK(status IN ('candidate','active','superseded','expired','forgotten','tombstoned')),
    importance       TEXT NOT NULL DEFAULT 'normal'
        CHECK(importance IN ('critical','important','normal','temporary','deprecated')),
    source           TEXT NOT NULL DEFAULT 'user_stated'
        CHECK(source IN ('user_stated','tool_verified','agent_inferred','import','system','personal','workspace','team_sync')),
    trust            TEXT NOT NULL DEFAULT 'normal'
        CHECK(trust IN ('trusted','normal','low','quarantined')),
    confidence       REAL NOT NULL DEFAULT 1.0,
    superseded_by    INTEGER REFERENCES memory_frames(id),
    supersedes       INTEGER REFERENCES memory_frames(id),
    conflicts_with   INTEGER REFERENCES memory_frames(id) ON DELETE SET NULL,
    expires_at       TEXT,
    pinned           INTEGER NOT NULL DEFAULT 0,
    verified_by_user INTEGER NOT NULL DEFAULT 0,
    access_count     INTEGER NOT NULL DEFAULT 0,
    created_at       TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%S', 'now')),
    event_time       TEXT,
    valid_from       TEXT,
    valid_to         TEXT,
    last_accessed    TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%S', 'now')),
    content_hash     TEXT,
    FOREIGN KEY (tenant_id, principal_id, namespace, gop_id)
        REFERENCES sessions(tenant_id, principal_id, namespace, gop_id)
);

CREATE INDEX IF NOT EXISTS idx_frames_gop_t ON memory_frames(gop_id, t);
CREATE INDEX IF NOT EXISTS idx_frames_type  ON memory_frames(frame_type, gop_id);
CREATE INDEX IF NOT EXISTS idx_frames_base  ON memory_frames(base_frame_id);
CREATE INDEX IF NOT EXISTS idx_frames_hash  ON memory_frames(content_hash);
CREATE INDEX IF NOT EXISTS idx_frames_event ON memory_frames(event_time);
CREATE INDEX IF NOT EXISTS idx_frames_scope_status
    ON memory_frames(tenant_id, principal_id, namespace, status, trust);
CREATE INDEX IF NOT EXISTS idx_frames_scope_gop_t
    ON memory_frames(tenant_id, principal_id, namespace, gop_id, t);
CREATE INDEX IF NOT EXISTS idx_frames_scope_hash
    ON memory_frames(tenant_id, principal_id, namespace, content_hash);
CREATE INDEX IF NOT EXISTS idx_frames_scope_event
    ON memory_frames(tenant_id, principal_id, namespace, event_time);

CREATE VIRTUAL TABLE IF NOT EXISTS memory_frames_fts USING fts5(
    content,
    folded_content,
    content_rowid='id',
    tokenize='porter unicode61'
);

CREATE TABLE IF NOT EXISTS memory_frame_chunks (
    id         INTEGER PRIMARY KEY AUTOINCREMENT,
    frame_id   INTEGER NOT NULL REFERENCES memory_frames(id) ON DELETE CASCADE,
    chunk_idx  INTEGER NOT NULL,
    content    TEXT NOT NULL,
    char_start INTEGER,
    char_end   INTEGER,
    UNIQUE(frame_id, chunk_idx)
);

CREATE TABLE IF NOT EXISTS memory_frame_lineage (
    id                  INTEGER PRIMARY KEY AUTOINCREMENT,
    derived_frame_id    INTEGER NOT NULL REFERENCES memory_frames(id) ON DELETE CASCADE,
    source_frame_id     INTEGER NOT NULL,
    source_frame_type   TEXT NOT NULL,
    source_content_hash TEXT,
    source_source       TEXT NOT NULL,
    source_trust        TEXT NOT NULL,
    source_created_at   TEXT NOT NULL,
    source_event_time   TEXT,
    operation           TEXT NOT NULL,
    recorded_at         TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%S', 'now'))
);

CREATE INDEX IF NOT EXISTS idx_lineage_derived ON memory_frame_lineage(derived_frame_id);
CREATE INDEX IF NOT EXISTS idx_lineage_source  ON memory_frame_lineage(source_frame_id);

CREATE TABLE IF NOT EXISTS knowledge_entities (
    id             INTEGER PRIMARY KEY AUTOINCREMENT,
    tenant_id      TEXT NOT NULL DEFAULT 'local',
    principal_id   TEXT NOT NULL DEFAULT 'default',
    namespace      TEXT NOT NULL DEFAULT 'personal',
    entity_type    TEXT,
    name           TEXT,
    canonical_name TEXT,
    properties     TEXT DEFAULT '{}',
    valid_from     TEXT DEFAULT (strftime('%Y-%m-%dT%H:%M:%S', 'now')),
    valid_to       TEXT,
    recorded_at    TEXT DEFAULT (strftime('%Y-%m-%dT%H:%M:%S', 'now'))
);

CREATE INDEX IF NOT EXISTS idx_kg_entities_canonical
    ON knowledge_entities(canonical_name);
CREATE INDEX IF NOT EXISTS idx_kg_entities_scope_name
    ON knowledge_entities(tenant_id, principal_id, namespace, entity_type, canonical_name);

CREATE TABLE IF NOT EXISTS knowledge_relations (
    id            INTEGER PRIMARY KEY AUTOINCREMENT,
    tenant_id     TEXT NOT NULL DEFAULT 'local',
    principal_id  TEXT NOT NULL DEFAULT 'default',
    namespace     TEXT NOT NULL DEFAULT 'personal',
    source_id     INTEGER REFERENCES knowledge_entities(id),
    target_id     INTEGER REFERENCES knowledge_entities(id),
    relation_type TEXT,
    confidence    REAL DEFAULT 1.0,
    properties    TEXT DEFAULT '{}',
    valid_from    TEXT DEFAULT (strftime('%Y-%m-%dT%H:%M:%S', 'now')),
    valid_to      TEXT,
    recorded_at   TEXT DEFAULT (strftime('%Y-%m-%dT%H:%M:%S', 'now')),
    UNIQUE(tenant_id, principal_id, namespace, source_id, target_id, relation_type)
);

CREATE INDEX IF NOT EXISTS idx_kg_relations_target
    ON knowledge_relations(target_id);
CREATE INDEX IF NOT EXISTS idx_kg_rel_scope_src
    ON knowledge_relations(tenant_id, principal_id, namespace, source_id);
CREATE INDEX IF NOT EXISTS idx_kg_rel_scope_tgt
    ON knowledge_relations(tenant_id, principal_id, namespace, target_id);

CREATE TABLE IF NOT EXISTS knowledge_relation_history (
    id                 INTEGER PRIMARY KEY AUTOINCREMENT,
    relation_id        INTEGER NOT NULL REFERENCES knowledge_relations(id) ON DELETE CASCADE,
    valid_from         TEXT NOT NULL,
    valid_to           TEXT NOT NULL,
    recorded_at        TEXT NOT NULL,
    closed_recorded_at TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%S', 'now'))
);

CREATE INDEX IF NOT EXISTS idx_kg_rel_history_rel
    ON knowledge_relation_history(relation_id);

CREATE TABLE IF NOT EXISTS kg_entity_frames (
    entity_id INTEGER REFERENCES knowledge_entities(id) ON DELETE CASCADE,
    frame_id  INTEGER REFERENCES memory_frames(id) ON DELETE CASCADE,
    PRIMARY KEY(entity_id, frame_id)
);

CREATE INDEX IF NOT EXISTS idx_kg_entity_frames_frame
    ON kg_entity_frames(frame_id);

CREATE TABLE IF NOT EXISTS kg_relation_frames (
    relation_id INTEGER NOT NULL REFERENCES knowledge_relations(id) ON DELETE CASCADE,
    frame_id    INTEGER NOT NULL REFERENCES memory_frames(id) ON DELETE CASCADE,
    PRIMARY KEY(relation_id, frame_id)
);

CREATE INDEX IF NOT EXISTS idx_kg_relation_frames_frame
    ON kg_relation_frames(frame_id);

CREATE TABLE IF NOT EXISTS source_events (
    id           INTEGER PRIMARY KEY AUTOINCREMENT,
    tenant_id    TEXT NOT NULL DEFAULT 'local',
    principal_id TEXT NOT NULL DEFAULT 'default',
    namespace    TEXT NOT NULL DEFAULT 'personal',
    event_id     TEXT NOT NULL,
    revision     INTEGER NOT NULL DEFAULT 1,
    source_type  TEXT NOT NULL,
    source_ref   TEXT NOT NULL,
    payload_json TEXT NOT NULL,
    payload_hash TEXT NOT NULL,
    created_at   TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%S', 'now')),
    UNIQUE(tenant_id, principal_id, namespace, event_id, revision)
);

CREATE INDEX IF NOT EXISTS idx_source_events_scope_ref
    ON source_events(tenant_id, principal_id, namespace, source_ref);

CREATE TABLE IF NOT EXISTS source_event_turns (
    id              INTEGER PRIMARY KEY AUTOINCREMENT,
    tenant_id       TEXT NOT NULL DEFAULT 'local',
    principal_id    TEXT NOT NULL DEFAULT 'default',
    namespace       TEXT NOT NULL DEFAULT 'personal',
    source_event_id INTEGER NOT NULL REFERENCES source_events(id) ON DELETE CASCADE,
    event_id        TEXT NOT NULL,
    revision        INTEGER NOT NULL DEFAULT 1,
    source_ref      TEXT NOT NULL,
    turn_index      INTEGER NOT NULL DEFAULT 0,
    message_id      TEXT,
    role            TEXT NOT NULL DEFAULT 'user',
    content         TEXT NOT NULL,
    folded_content  TEXT NOT NULL DEFAULT '',
    observed_at     TEXT,
    consolidated    INTEGER NOT NULL DEFAULT 0,
    created_at      TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%S', 'now')),
    UNIQUE(source_event_id, turn_index)
);

CREATE INDEX IF NOT EXISTS idx_event_turns_scope_status
    ON source_event_turns(tenant_id, principal_id, namespace, consolidated);
CREATE INDEX IF NOT EXISTS idx_event_turns_scope_ref
    ON source_event_turns(tenant_id, principal_id, namespace, source_ref);

CREATE VIRTUAL TABLE IF NOT EXISTS source_event_turns_fts USING fts5(
    content,
    folded_content,
    content_rowid='id',
    tokenize='porter unicode61'
);

CREATE TABLE IF NOT EXISTS memory_provenance (
    id              INTEGER PRIMARY KEY AUTOINCREMENT,
    tenant_id       TEXT NOT NULL DEFAULT 'local',
    principal_id    TEXT NOT NULL DEFAULT 'default',
    namespace       TEXT NOT NULL DEFAULT 'personal',
    frame_id        INTEGER NOT NULL REFERENCES memory_frames(id) ON DELETE CASCADE,
    source_event_id INTEGER REFERENCES source_events(id) ON DELETE SET NULL,
    source_type     TEXT NOT NULL,
    source_ref      TEXT NOT NULL,
    message_id      TEXT,
    verbatim_span   TEXT,
    span_start      INTEGER,
    span_end        INTEGER,
    message_role    TEXT,
    observed_at     TEXT,
    span_verified   INTEGER NOT NULL DEFAULT 0,
    created_at      TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%S', 'now'))
);

CREATE INDEX IF NOT EXISTS idx_provenance_frame
    ON memory_provenance(frame_id);
CREATE INDEX IF NOT EXISTS idx_provenance_scope_ref
    ON memory_provenance(tenant_id, principal_id, namespace, source_ref);

CREATE TABLE IF NOT EXISTS memory_tombstones (
    id              INTEGER PRIMARY KEY AUTOINCREMENT,
    tenant_id       TEXT NOT NULL DEFAULT 'local',
    principal_id    TEXT NOT NULL DEFAULT 'default',
    namespace       TEXT NOT NULL DEFAULT 'personal',
    content_hash    TEXT NOT NULL,
    reason          TEXT NOT NULL CHECK(reason IN ('dismissed','forgotten','retracted')),
    source_event_id TEXT,
    source_ref      TEXT,
    frame_id        INTEGER,
    created_at      TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%S', 'now'))
);

CREATE INDEX IF NOT EXISTS idx_tombstones_scope_hash
    ON memory_tombstones(tenant_id, principal_id, namespace, content_hash);
CREATE INDEX IF NOT EXISTS idx_tombstones_scope_event
    ON memory_tombstones(tenant_id, principal_id, namespace, source_event_id);

CREATE TABLE IF NOT EXISTS memory_frame_keys (
    frame_id        INTEGER PRIMARY KEY REFERENCES memory_frames(id) ON DELETE CASCADE,
    suppression_key TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS memory_tombstone_keys (
    tombstone_id    INTEGER PRIMARY KEY REFERENCES memory_tombstones(id) ON DELETE CASCADE,
    suppression_key TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_tombstone_keys_suppression
    ON memory_tombstone_keys(suppression_key);

CREATE TABLE IF NOT EXISTS scope_generations (
    tenant_id    TEXT NOT NULL,
    principal_id TEXT NOT NULL,
    namespace    TEXT NOT NULL,
    generation   INTEGER NOT NULL DEFAULT 0,
    updated_at   TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%S', 'now')),
    PRIMARY KEY (tenant_id, principal_id, namespace)
);

CREATE TABLE IF NOT EXISTS memory_jobs (
    id                INTEGER PRIMARY KEY AUTOINCREMENT,
    tenant_id         TEXT NOT NULL DEFAULT 'local',
    principal_id      TEXT NOT NULL DEFAULT 'default',
    namespace         TEXT NOT NULL DEFAULT 'personal',
    job_type          TEXT NOT NULL DEFAULT 'ingest_event',
    dedup_key         TEXT NOT NULL,
    payload           TEXT NOT NULL DEFAULT '{}',
    payload_hash      TEXT NOT NULL DEFAULT '',
    status            TEXT NOT NULL DEFAULT 'queued'
        CHECK(status IN ('queued','leased','succeeded','dead_letter')),
    attempt_count     INTEGER NOT NULL DEFAULT 0,
    max_attempts      INTEGER NOT NULL DEFAULT 3,
    scope_generation  INTEGER NOT NULL DEFAULT 0,
    worker_id         TEXT,
    lease_expires_at  TEXT,
    available_at      TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%S', 'now')),
    last_error        TEXT,
    created_at        TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%S', 'now')),
    updated_at        TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%S', 'now')),
    UNIQUE(tenant_id, principal_id, namespace, job_type, dedup_key)
);

CREATE INDEX IF NOT EXISTS idx_memory_jobs_status_lease
    ON memory_jobs(status, lease_expires_at);
CREATE INDEX IF NOT EXISTS idx_memory_jobs_scope
    ON memory_jobs(tenant_id, principal_id, namespace, status);
CREATE UNIQUE INDEX IF NOT EXISTS idx_memory_jobs_one_leased_per_scope
    ON memory_jobs(tenant_id, principal_id, namespace)
    WHERE status = 'leased';

CREATE TABLE IF NOT EXISTS working_memory_states (
    id               INTEGER PRIMARY KEY AUTOINCREMENT,
    tenant_id        TEXT NOT NULL DEFAULT 'local',
    principal_id     TEXT NOT NULL DEFAULT 'default',
    namespace        TEXT NOT NULL DEFAULT 'personal',
    session_key      TEXT NOT NULL DEFAULT 'default',
    project_id       TEXT,
    status           TEXT NOT NULL DEFAULT 'active'
        CHECK(status IN ('active','archived')),
    goal             TEXT NOT NULL DEFAULT '',
    plan_markdown    TEXT NOT NULL DEFAULT '',
    constraints_json TEXT NOT NULL DEFAULT '[]',
    todos_json       TEXT NOT NULL DEFAULT '[]',
    blockers_json    TEXT NOT NULL DEFAULT '[]',
    handoff_notes    TEXT NOT NULL DEFAULT '',
    compaction_count INTEGER NOT NULL DEFAULT 0,
    created_at       TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%S', 'now')),
    updated_at       TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%S', 'now')),
    UNIQUE(tenant_id, principal_id, namespace, session_key)
);

CREATE INDEX IF NOT EXISTS idx_working_memory_scope_status
    ON working_memory_states(tenant_id, principal_id, namespace, status);

CREATE TABLE IF NOT EXISTS procedure_metadata (
    frame_id            INTEGER PRIMARY KEY REFERENCES memory_frames(id) ON DELETE CASCADE,
    tenant_id           TEXT NOT NULL DEFAULT 'local',
    principal_id        TEXT NOT NULL DEFAULT 'default',
    namespace           TEXT NOT NULL DEFAULT 'personal',
    name                TEXT NOT NULL,
    trigger_condition   TEXT NOT NULL DEFAULT '',
    environment_json    TEXT NOT NULL DEFAULT '{}',
    steps_json          TEXT NOT NULL DEFAULT '[]',
    pitfalls_json       TEXT NOT NULL DEFAULT '[]',
    verification_status TEXT NOT NULL DEFAULT 'hypothesis'
        CHECK(verification_status IN ('hypothesis','supported','tested','refuted')),
    receipts_json       TEXT NOT NULL DEFAULT '[]',
    procedure_revision  INTEGER NOT NULL DEFAULT 1,
    definition_hash     TEXT NOT NULL DEFAULT '',
    updated_at          TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%S', 'now'))
);

CREATE INDEX IF NOT EXISTS idx_procedure_meta_scope_status
    ON procedure_metadata(tenant_id, principal_id, namespace, verification_status);

CREATE TABLE IF NOT EXISTS transcript_units (
    id              INTEGER PRIMARY KEY AUTOINCREMENT,
    tenant_id       TEXT NOT NULL DEFAULT 'local',
    principal_id    TEXT NOT NULL DEFAULT 'default',
    namespace       TEXT NOT NULL DEFAULT 'personal',
    source_event_id INTEGER NOT NULL REFERENCES source_events(id) ON DELETE CASCADE,
    unit_ordinal    INTEGER NOT NULL DEFAULT 0,
    session_key     TEXT,
    speaker         TEXT,
    event_date      TEXT,
    content         TEXT NOT NULL,
    dated_content   TEXT NOT NULL DEFAULT '',
    entities_json   TEXT NOT NULL DEFAULT '[]',
    is_user         INTEGER NOT NULL DEFAULT 0,
    bytes           INTEGER NOT NULL DEFAULT 0,
    status          TEXT NOT NULL DEFAULT 'active'
        CHECK(status IN ('active','superseded','retracted')),
    created_at      TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%S', 'now')),
    UNIQUE(source_event_id, unit_ordinal)
);

CREATE INDEX IF NOT EXISTS idx_transcript_units_scope_status
    ON transcript_units(tenant_id, principal_id, namespace, status, event_date);
CREATE INDEX IF NOT EXISTS idx_transcript_units_event
    ON transcript_units(source_event_id);

CREATE TABLE IF NOT EXISTS frame_token_vectors (
    frame_id INTEGER PRIMARY KEY REFERENCES memory_frames(id) ON DELETE CASCADE,
    multivec_blob BLOB NOT NULL
);

CREATE TABLE IF NOT EXISTS chunk_token_vectors (
    chunk_id INTEGER PRIMARY KEY REFERENCES memory_frame_chunks(id) ON DELETE CASCADE,
    multivec_blob BLOB NOT NULL
);

CREATE TABLE IF NOT EXISTS transcript_unit_vec (
    unit_id       INTEGER PRIMARY KEY REFERENCES transcript_units(id) ON DELETE CASCADE,
    dim           INTEGER NOT NULL,
    mean_vec_blob BLOB,
    multivec_blob BLOB NOT NULL
);

CREATE VIRTUAL TABLE IF NOT EXISTS transcript_units_fts USING fts5(
    scope_status,
    search_content,
    content_rowid='id',
    tokenize='unicode61 remove_diacritics 2'
);

CREATE TABLE IF NOT EXISTS distilled_observations (
    id                    INTEGER PRIMARY KEY AUTOINCREMENT,
    tenant_id             TEXT NOT NULL DEFAULT 'local',
    principal_id          TEXT NOT NULL DEFAULT 'default',
    namespace             TEXT NOT NULL DEFAULT 'personal',
    session_key           TEXT NOT NULL,
    fact                  TEXT NOT NULL,
    event_date            TEXT,
    session_date          TEXT,
    kind                  TEXT NOT NULL DEFAULT 'fact',
    entities_json         TEXT NOT NULL DEFAULT '[]',
    source_event_ids_json TEXT NOT NULL DEFAULT '[]',
    source_turn_ids_json  TEXT NOT NULL DEFAULT '[]',
    multivec_blob         BLOB,
    status                TEXT NOT NULL DEFAULT 'active'
        CHECK(status IN ('active','superseded','retracted')),
    created_at            TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%S', 'now'))
);

CREATE INDEX IF NOT EXISTS idx_distilled_obs_scope_status
    ON distilled_observations(tenant_id, principal_id, namespace, status, session_key);

CREATE TABLE IF NOT EXISTS scope_profiles (
    tenant_id             TEXT NOT NULL DEFAULT 'local',
    principal_id          TEXT NOT NULL DEFAULT 'default',
    namespace             TEXT NOT NULL DEFAULT 'personal',
    profile_key           TEXT NOT NULL,
    content               TEXT NOT NULL,
    source_event_ids_json TEXT NOT NULL DEFAULT '[]',
    updated_at            TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%S', 'now')),
    PRIMARY KEY (tenant_id, principal_id, namespace, profile_key)
);
