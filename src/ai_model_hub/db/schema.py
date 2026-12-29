SCHEMA_VERSION = 2

SCHEMA = """
CREATE TABLE conversations (
    id TEXT PRIMARY KEY,
    title TEXT NOT NULL,
    mode TEXT NOT NULL CHECK (mode IN ('thinking', 'normal', 'standard')),
    system_prompt TEXT NOT NULL DEFAULT '',
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL,
    archived INTEGER NOT NULL DEFAULT 0 CHECK (archived IN (0, 1))
);
CREATE TABLE messages (
    id TEXT PRIMARY KEY,
    conversation_id TEXT NOT NULL REFERENCES conversations(id) ON DELETE CASCADE,
    role TEXT NOT NULL CHECK (role IN ('user', 'assistant')),
    content TEXT NOT NULL,
    provider TEXT,
    model_id TEXT,
    created_at TEXT NOT NULL,
    position INTEGER NOT NULL,
    UNIQUE (conversation_id, position)
);
CREATE TABLE token_usage (
    id INTEGER PRIMARY KEY,
    conversation_id TEXT NOT NULL REFERENCES conversations(id) ON DELETE CASCADE,
    response_message_id TEXT NOT NULL UNIQUE REFERENCES messages(id) ON DELETE CASCADE,
    provider TEXT NOT NULL,
    model_id TEXT NOT NULL,
    input_tokens INTEGER,
    output_tokens INTEGER,
    cache_creation_tokens INTEGER,
    cache_read_tokens INTEGER,
    requested_at TEXT NOT NULL
);
CREATE TABLE requests (
    request_id TEXT PRIMARY KEY,
    conversation_id TEXT NOT NULL REFERENCES conversations(id) ON DELETE CASCADE,
    response_message_id TEXT NOT NULL REFERENCES messages(id) ON DELETE CASCADE
);
CREATE INDEX messages_conversation_order ON messages(conversation_id, position);
CREATE INDEX conversations_updated ON conversations(updated_at);
CREATE INDEX token_usage_conversation ON token_usage(conversation_id);
"""

MIGRATION_2 = (
    "ALTER TABLE conversations ADD COLUMN specialization_id TEXT",
    "ALTER TABLE token_usage ADD COLUMN estimated_cost TEXT",
    "ALTER TABLE token_usage ADD COLUMN cost_currency TEXT",
    "ALTER TABLE token_usage ADD COLUMN tariff_snapshot TEXT",
    "CREATE TABLE local_settings (name TEXT PRIMARY KEY, value TEXT NOT NULL)",
)
