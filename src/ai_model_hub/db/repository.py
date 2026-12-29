import sqlite3
from dataclasses import dataclass
from datetime import datetime, timezone
from uuid import uuid4

from ai_model_hub.config import Mode
from ai_model_hub.core.models import Message, ModelResponse
from ai_model_hub.db.connection import Database


def now() -> str:
    return datetime.now(timezone.utc).isoformat()


@dataclass(frozen=True)
class Conversation:
    id: str
    title: str
    mode: Mode
    system_prompt: str
    created_at: str
    updated_at: str
    archived: bool
    specialization_id: str | None = None


class ConversationRepository:
    def __init__(self, database: Database):
        self.database = database

    @staticmethod
    def _conversation(row: sqlite3.Row) -> Conversation:
        return Conversation(row["id"], row["title"], Mode(row["mode"]), row["system_prompt"],
                            row["created_at"], row["updated_at"], bool(row["archived"]), row["specialization_id"])

    def create(self, title: str, mode: Mode = Mode.THINKING, system_prompt: str = "",
               specialization_id: str | None = None) -> Conversation:
        identifier, timestamp = str(uuid4()), now()
        with self.database.connect() as connection:
            connection.execute(
                "INSERT INTO conversations (id, title, mode, system_prompt, created_at, updated_at, archived, specialization_id) "
                "VALUES (?, ?, ?, ?, ?, ?, 0, ?)",
                (identifier, title, mode.value, system_prompt, timestamp, timestamp, specialization_id),
            )
        return self.get(identifier)

    def get(self, identifier: str) -> Conversation:
        with self.database.connect() as connection:
            row = connection.execute("SELECT * FROM conversations WHERE id = ?", (identifier,)).fetchone()
        if row is None:
            raise LookupError("Диалог не найден")
        return self._conversation(row)

    def list(self, include_archived: bool = False) -> list[Conversation]:
        with self.database.connect() as connection:
            rows = connection.execute(
                "SELECT * FROM conversations WHERE (? = 1 OR archived = 0) ORDER BY updated_at DESC, id",
                (int(include_archived),),
            ).fetchall()
        return [self._conversation(row) for row in rows]

    def update(self, identifier: str, *, title: str | None = None,
               archived: bool | None = None, mode: Mode | None = None,
               specialization_id: str | None = None, system_prompt: str | None = None) -> Conversation:
        current = self.get(identifier)
        with self.database.connect() as connection:
            connection.execute(
                "UPDATE conversations SET title = ?, archived = ?, mode = ?, updated_at = ?, "
                "specialization_id = ?, system_prompt = ? WHERE id = ?",
                (current.title if title is None else title,
                 int(current.archived if archived is None else archived),
                 (mode or current.mode).value, now(),
                 current.specialization_id if specialization_id is None else specialization_id,
                 current.system_prompt if system_prompt is None else system_prompt, identifier),
            )
        return self.get(identifier)

    def delete(self, identifier: str) -> None:
        with self.database.connect() as connection:
            cursor = connection.execute("DELETE FROM conversations WHERE id = ?", (identifier,))
            if cursor.rowcount != 1:
                raise LookupError("Диалог не найден")

    def history(self, identifier: str) -> tuple[Message, ...]:
        self.get(identifier)
        with self.database.connect() as connection:
            rows = connection.execute(
                "SELECT role, content FROM messages WHERE conversation_id = ? ORDER BY position",
                (identifier,),
            ).fetchall()
        return tuple(Message(row["role"], row["content"]) for row in rows)

    def saved_response(self, request_id: str, conversation_id: str) -> bool:
        with self.database.connect() as connection:
            row = connection.execute("SELECT conversation_id FROM requests WHERE request_id = ?", (request_id,)).fetchone()
        if row and row["conversation_id"] != conversation_id:
            raise ValueError("Идентификатор запроса принадлежит другому диалогу")
        return row is not None

    def save_exchange(self, conversation_id: str, request_id: str, user_text: str,
                      response: ModelResponse, provider: str, cost=None, requested_at: str | None = None) -> None:
        if self.saved_response(request_id, conversation_id):
            return
        self.get(conversation_id)
        with self.database.connect() as connection:
            position = connection.execute(
                "SELECT COALESCE(MAX(position), 0) FROM messages WHERE conversation_id = ?",
                (conversation_id,),
            ).fetchone()[0]
            timestamp = requested_at or now()
            user_id, response_id = str(uuid4()), str(uuid4())
            connection.execute(
                "INSERT INTO messages VALUES (?, ?, 'user', ?, NULL, NULL, ?, ?)",
                (user_id, conversation_id, user_text, timestamp, position + 1),
            )
            connection.execute(
                "INSERT INTO messages VALUES (?, ?, 'assistant', ?, ?, ?, ?, ?)",
                (response_id, conversation_id, response.text, provider, response.model_id,
                 timestamp, position + 2),
            )
            usage = response.usage
            def valid_token(value):
                return value if type(value) is int and 0 <= value <= 2**63 - 1 else None
            connection.execute(
                    "INSERT INTO token_usage (conversation_id, response_message_id, provider, model_id, "
                    "input_tokens, output_tokens, cache_creation_tokens, cache_read_tokens, requested_at, "
                    "estimated_cost, cost_currency, tariff_snapshot) "
                    "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                    (conversation_id, response_id, provider, response.model_id, valid_token(usage.input_tokens) if usage else None,
                     valid_token(usage.output_tokens) if usage else None,
                     valid_token(usage.cache_creation_tokens) if usage else None,
                     valid_token(usage.cache_read_tokens) if usage else None, timestamp,
                     str(cost.amount) if cost and cost.amount is not None else None,
                     cost.currency if cost else None, cost.tariff_snapshot if cost else None),
                )
            connection.execute("INSERT INTO requests VALUES (?, ?, ?)",
                               (request_id, conversation_id, response_id))
            connection.execute("UPDATE conversations SET updated_at = ? WHERE id = ?",
                               (timestamp, conversation_id))
