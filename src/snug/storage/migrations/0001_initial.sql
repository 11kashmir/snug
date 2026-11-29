-- Timestamps are ISO 8601 UTC text. JSON columns hold serialized Pydantic models.

CREATE TABLE jobs (
    id            TEXT PRIMARY KEY,
    created_at    TEXT NOT NULL,
    updated_at    TEXT NOT NULL,
    endpoint      TEXT NOT NULL,   -- providers.yaml endpoint name
    model         TEXT NOT NULL,
    request       TEXT NOT NULL,   -- JSON LLMRequest
    state         TEXT NOT NULL DEFAULT 'queued'
                  CHECK (state IN ('queued', 'submitted', 'completed',
                                   'failed', 'cancelled', 'expired')),
    batch_id      TEXT,            -- provider batch id, once submitted
    custom_id     TEXT,            -- id of this request inside the provider batch
    result        TEXT,            -- JSON LLMResult, when completed
    error         TEXT,            -- error message, when failed
    attempts      INTEGER NOT NULL DEFAULT 0,
    purpose       TEXT NOT NULL,
    external_ref  TEXT
);

CREATE INDEX idx_jobs_state ON jobs (state);
CREATE INDEX idx_jobs_batch_id ON jobs (batch_id);

CREATE TABLE request_log (
    id                  INTEGER PRIMARY KEY AUTOINCREMENT,
    created_at          TEXT NOT NULL,
    endpoint            TEXT NOT NULL,
    model               TEXT NOT NULL,
    mode                TEXT NOT NULL CHECK (mode IN ('live', 'batch')),
    purpose             TEXT NOT NULL,
    external_ref        TEXT,
    job_id              TEXT REFERENCES jobs (id),  -- set for batch rows
    provider_request_id TEXT,
    input_tokens        INTEGER NOT NULL DEFAULT 0,
    output_tokens       INTEGER NOT NULL DEFAULT 0,
    cache_read_tokens   INTEGER NOT NULL DEFAULT 0,
    cache_write_tokens  INTEGER NOT NULL DEFAULT 0,
    latency_ms          INTEGER,
    status              TEXT NOT NULL,   -- normalised finish reason, or 'error'
    error_type          TEXT
);

CREATE INDEX idx_request_log_created_at ON request_log (created_at);
