from __future__ import annotations

import hashlib
import hmac
import json
import sqlite3
from collections import deque
from collections.abc import Iterable
from datetime import UTC, datetime
from enum import StrEnum
from pathlib import Path
from typing import Any
from uuid import UUID, uuid4

from pydantic import Field, model_validator
from sqlalchemy import Engine, create_engine, text

from agentshield_fw.core.pipeline import AuditEvent
from agentshield_fw.core.schemas import StrictSchema
from agentshield_fw.core.security import local_development_key

LEDGER_SIGNATURE_PREFIX = "hmac-sha256:"
DEFAULT_LOCAL_DEV_AUDIT_MATERIAL = local_development_key("audit")
POSTGRES_AUDIT_DDL = """
CREATE TABLE IF NOT EXISTS audit_ledger (
    sequence_number BIGINT PRIMARY KEY,
    ledger_id UUID NOT NULL,
    created_at TIMESTAMPTZ NOT NULL,
    record_hash CHAR(64) NOT NULL,
    previous_hash CHAR(64) NOT NULL,
    key_id VARCHAR(128) NOT NULL,
    signature TEXT NOT NULL,
    payload JSONB NOT NULL
)
"""
POSTGRES_AUDIT_INSERT = """
INSERT INTO audit_ledger (
    sequence_number, ledger_id, created_at, record_hash,
    previous_hash, key_id, signature, payload
) VALUES (
    :sequence_number, :ledger_id, :created_at, :record_hash,
    :previous_hash, :key_id, :signature, CAST(:payload AS JSONB)
)
"""
POSTGRES_AUDIT_SELECT = "SELECT payload::text FROM audit_ledger ORDER BY sequence_number ASC"


class AuditStoreDialect(StrEnum):
    SQLITE = "sqlite"
    POSTGRESQL = "postgresql"


class AuditVerificationStatus(StrEnum):
    VALID = "valid"
    TAMPERED = "tampered"
    EMPTY = "empty"


class AuditKey(StrictSchema):
    key_id: str = Field(min_length=2, max_length=128)
    secret: str = Field(min_length=8, repr=False)
    active_from: datetime = Field(default_factory=lambda: datetime.now(UTC))
    active_until: datetime | None = None

    def is_active(self, now: datetime) -> bool:
        return self.active_from <= now and (self.active_until is None or self.active_until > now)


class AuditKeyRing(StrictSchema):
    keys: tuple[AuditKey, ...]
    active_key_id: str = Field(min_length=2, max_length=128)

    @model_validator(mode="after")
    def active_key_must_exist(self) -> AuditKeyRing:
        if self.active_key_id not in {key.key_id for key in self.keys}:
            msg = "active_key_id must reference a configured key"
            raise ValueError(msg)
        return self

    @classmethod
    def local_dev(
        cls,
        key_material: str = DEFAULT_LOCAL_DEV_AUDIT_MATERIAL,
    ) -> AuditKeyRing:
        return cls(
            keys=(
                AuditKey(
                    key_id="local-dev-v1",
                    secret=key_material,
                    active_from=datetime(1970, 1, 1, tzinfo=UTC),
                ),
            ),
            active_key_id="local-dev-v1",
        )

    def active_key(self, now: datetime | None = None) -> AuditKey:
        current = now or datetime.now(UTC)
        for key in self.keys:
            if key.key_id == self.active_key_id and key.is_active(current):
                return key
        msg = "active audit key is not usable at the current time"
        raise ValueError(msg)

    def key_for(self, key_id: str) -> AuditKey:
        for key in self.keys:
            if key.key_id == key_id:
                return key
        msg = f"audit key not found: {key_id}"
        raise ValueError(msg)

    def rotate(
        self, new_key_id: str, new_secret: str, *, now: datetime | None = None
    ) -> AuditKeyRing:
        current = now or datetime.now(UTC)
        closed_keys = tuple(
            (
                key.model_copy(update={"active_until": current})
                if key.key_id == self.active_key_id
                else key
            )
            for key in self.keys
        )
        return AuditKeyRing(
            keys=(
                *closed_keys,
                AuditKey(key_id=new_key_id, secret=new_secret, active_from=current),
            ),
            active_key_id=new_key_id,
        )


class ProvenanceNode(StrictSchema):
    node_id: str = Field(min_length=2, max_length=160)
    node_type: str = Field(min_length=2, max_length=80)
    hash_value: str | None = Field(default=None, min_length=16, max_length=128)
    metadata: dict[str, Any] = Field(default_factory=dict)


class ProvenanceEdge(StrictSchema):
    source_id: str = Field(min_length=2, max_length=160)
    target_id: str = Field(min_length=2, max_length=160)
    relation: str = Field(min_length=2, max_length=80)


class ProvenanceGraph(StrictSchema):
    nodes: tuple[ProvenanceNode, ...] = Field(default_factory=tuple)
    edges: tuple[ProvenanceEdge, ...] = Field(default_factory=tuple)

    @classmethod
    def from_audit_event(cls, event: AuditEvent) -> ProvenanceGraph:
        nodes = (
            ProvenanceNode(
                node_id=str(event.request_id),
                node_type="request",
                hash_value=event.request_hash,
            ),
            ProvenanceNode(node_id=str(event.intent_id), node_type="intent"),
            ProvenanceNode(node_id=str(event.trace_id), node_type="decision_trace"),
            ProvenanceNode(
                node_id=str(event.event_id),
                node_type="audit_event",
                hash_value=stable_json_hash(event.model_dump(mode="json")),
            ),
        )
        edges = (
            ProvenanceEdge(
                source_id=str(event.request_id),
                target_id=str(event.intent_id),
                relation="derived_intent",
            ),
            ProvenanceEdge(
                source_id=str(event.intent_id),
                target_id=str(event.trace_id),
                relation="evaluated_by",
            ),
            ProvenanceEdge(
                source_id=str(event.trace_id), target_id=str(event.event_id), relation="recorded_as"
            ),
        )
        return cls(nodes=nodes, edges=edges)


class AuditLedgerRecord(StrictSchema):
    sequence_number: int = Field(ge=1)
    ledger_id: UUID = Field(default_factory=uuid4)
    created_at: datetime = Field(default_factory=lambda: datetime.now(UTC))
    event: AuditEvent
    previous_hash: str = Field(min_length=64, max_length=64)
    event_hash: str = Field(min_length=64, max_length=64)
    record_hash: str = Field(min_length=64, max_length=64)
    key_id: str = Field(min_length=2, max_length=128)
    signature: str = Field(min_length=16)
    provenance: ProvenanceGraph


class AuditReplayFinding(StrictSchema):
    sequence_number: int = Field(ge=0)
    finding: str = Field(min_length=3, max_length=500)


class AuditReplayReport(StrictSchema):
    status: AuditVerificationStatus
    checked_records: int = Field(ge=0)
    findings: tuple[AuditReplayFinding, ...] = Field(default_factory=tuple)
    head_hash: str | None = Field(default=None, min_length=64, max_length=64)

    @property
    def valid(self) -> bool:
        return self.status is AuditVerificationStatus.VALID


class AuditExport(StrictSchema):
    exported_at: datetime = Field(default_factory=lambda: datetime.now(UTC))
    record_count: int = Field(ge=0)
    head_hash: str | None = Field(default=None, min_length=64, max_length=64)
    records: tuple[AuditLedgerRecord, ...] = Field(default_factory=tuple)


class RedisAuditQueueFallback:
    """Redis-shaped in-memory queue/rate-limit fallback for offline tests."""

    def __init__(self, *, max_events_per_window: int = 100) -> None:
        self.max_events_per_window = max_events_per_window
        self._queue: deque[AuditLedgerRecord] = deque()
        self._counters: dict[str, int] = {}

    def enqueue(self, record: AuditLedgerRecord) -> bool:
        key = record.event.user_id
        count = self._counters.get(key, 0) + 1
        self._counters[key] = count
        if count > self.max_events_per_window:
            return False
        self._queue.append(record)
        return True

    def dequeue_all(self) -> tuple[AuditLedgerRecord, ...]:
        items = tuple(self._queue)
        self._queue.clear()
        return items

    def size(self) -> int:
        return len(self._queue)


class AuditLedger:
    def __init__(
        self,
        *,
        keyring: AuditKeyRing | None = None,
        ledger_path: Path | None = None,
    ) -> None:
        self.keyring = keyring or AuditKeyRing.local_dev()
        self.ledger_path = ledger_path
        self._records: list[AuditLedgerRecord] = []

    @property
    def records(self) -> tuple[AuditLedgerRecord, ...]:
        return tuple(self._records)

    def append(self, event: AuditEvent, *, now: datetime | None = None) -> AuditLedgerRecord:
        current = now or datetime.now(UTC)
        previous_hash = self._records[-1].record_hash if self._records else genesis_hash()
        event_hash = stable_json_hash(event.model_dump(mode="json"))
        key = self.keyring.active_key(current)
        unsigned = {
            "sequence_number": len(self._records) + 1,
            "event_hash": event_hash,
            "previous_hash": previous_hash,
            "key_id": key.key_id,
        }
        record_hash = stable_json_hash(unsigned)
        signature = sign_payload(unsigned | {"record_hash": record_hash}, key.secret)
        record = AuditLedgerRecord(
            sequence_number=len(self._records) + 1,
            created_at=current,
            event=event,
            previous_hash=previous_hash,
            event_hash=event_hash,
            record_hash=record_hash,
            key_id=key.key_id,
            signature=signature,
            provenance=ProvenanceGraph.from_audit_event(event),
        )
        self._records.append(record)
        if self.ledger_path is not None:
            append_jsonl_record(record, self.ledger_path)
        return record

    def verify(self) -> AuditReplayReport:
        return verify_ledger_records(self._records, self.keyring)

    def export(self) -> AuditExport:
        head = self._records[-1].record_hash if self._records else None
        return AuditExport(record_count=len(self._records), head_hash=head, records=self.records)


class AuditEventStore:
    def __init__(self, database_url: str, *, offline: bool = False) -> None:
        self.database_url = database_url
        self.dialect = dialect_for_url(database_url)
        self.sqlite_path = (
            sqlite_path_from_url(database_url) if self.dialect is AuditStoreDialect.SQLITE else None
        )
        self.offline = offline
        self._engine: Engine | None = None

    def initialize(self) -> None:
        if self.dialect is AuditStoreDialect.POSTGRESQL:
            if self.offline:
                return
            with self.engine.begin() as connection:
                connection.execute(text(POSTGRES_AUDIT_DDL))
            return
        if self.sqlite_path is None:
            msg = "sqlite audit store path is not configured"
            raise ValueError(msg)
        self.sqlite_path.parent.mkdir(parents=True, exist_ok=True)
        with sqlite3.connect(self.sqlite_path) as connection:
            connection.execute("""
                CREATE TABLE IF NOT EXISTS audit_ledger (
                    sequence_number INTEGER PRIMARY KEY,
                    ledger_id TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    record_hash TEXT NOT NULL,
                    previous_hash TEXT NOT NULL,
                    key_id TEXT NOT NULL,
                    signature TEXT NOT NULL,
                    payload TEXT NOT NULL
                )
                """)

    def append(self, record: AuditLedgerRecord) -> None:
        if self.dialect is AuditStoreDialect.POSTGRESQL:
            if self.offline:
                return
            self.initialize()
            with self.engine.begin() as connection:
                connection.execute(
                    text(POSTGRES_AUDIT_INSERT),
                    {
                        "sequence_number": record.sequence_number,
                        "ledger_id": str(record.ledger_id),
                        "created_at": record.created_at,
                        "record_hash": record.record_hash,
                        "previous_hash": record.previous_hash,
                        "key_id": record.key_id,
                        "signature": record.signature,
                        "payload": json.dumps(record.model_dump(mode="json"), sort_keys=True),
                    },
                )
            return
        if self.sqlite_path is None:
            msg = "sqlite audit store path is not configured"
            raise ValueError(msg)
        self.initialize()
        with sqlite3.connect(self.sqlite_path) as connection:
            connection.execute(
                """
                INSERT INTO audit_ledger (
                    sequence_number, ledger_id, created_at, record_hash,
                    previous_hash, key_id, signature, payload
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    record.sequence_number,
                    str(record.ledger_id),
                    record.created_at.isoformat(),
                    record.record_hash,
                    record.previous_hash,
                    record.key_id,
                    record.signature,
                    json.dumps(record.model_dump(mode="json"), sort_keys=True),
                ),
            )

    def fetch_all(self) -> tuple[AuditLedgerRecord, ...]:
        if self.dialect is AuditStoreDialect.POSTGRESQL:
            if self.offline:
                return ()
            self.initialize()
            with self.engine.connect() as connection:
                rows = connection.execute(text(POSTGRES_AUDIT_SELECT)).scalars().all()
            return tuple(AuditLedgerRecord.model_validate_json(row) for row in rows)
        if self.sqlite_path is None:
            msg = "sqlite audit store path is not configured"
            raise ValueError(msg)
        self.initialize()
        with sqlite3.connect(self.sqlite_path) as connection:
            rows = connection.execute(
                "SELECT payload FROM audit_ledger ORDER BY sequence_number ASC"
            ).fetchall()
        return tuple(AuditLedgerRecord.model_validate_json(row[0]) for row in rows)

    @property
    def engine(self) -> Engine:
        if self._engine is None:
            self._engine = create_engine(self.database_url)
        return self._engine


def append_jsonl_record(record: AuditLedgerRecord, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(record.model_dump(mode="json"), sort_keys=True) + "\n")


def read_jsonl_ledger(path: Path) -> tuple[AuditLedgerRecord, ...]:
    if not path.exists():
        return ()
    records: list[AuditLedgerRecord] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            records.append(AuditLedgerRecord.model_validate_json(line))
    return tuple(records)


def export_audit_ledger(records: Iterable[AuditLedgerRecord], path: Path) -> AuditExport:
    values = tuple(records)
    export = AuditExport(
        record_count=len(values),
        head_hash=values[-1].record_hash if values else None,
        records=values,
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(export.model_dump(mode="json"), sort_keys=True, indent=2), encoding="utf-8"
    )
    return export


def verify_ledger_records(
    records: Iterable[AuditLedgerRecord],
    keyring: AuditKeyRing,
) -> AuditReplayReport:
    values = tuple(records)
    if not values:
        return AuditReplayReport(status=AuditVerificationStatus.EMPTY, checked_records=0)
    findings: list[AuditReplayFinding] = []
    expected_previous = genesis_hash()
    for index, record in enumerate(values, start=1):
        if record.sequence_number != index:
            findings.append(AuditReplayFinding(sequence_number=index, finding="sequence gap"))
        if record.previous_hash != expected_previous:
            findings.append(
                AuditReplayFinding(
                    sequence_number=record.sequence_number, finding="hash chain break"
                )
            )
        expected_event_hash = stable_json_hash(record.event.model_dump(mode="json"))
        if record.event_hash != expected_event_hash:
            findings.append(
                AuditReplayFinding(
                    sequence_number=record.sequence_number, finding="event hash mismatch"
                )
            )
        unsigned = {
            "sequence_number": record.sequence_number,
            "event_hash": record.event_hash,
            "previous_hash": record.previous_hash,
            "key_id": record.key_id,
        }
        expected_hash = stable_json_hash(unsigned)
        if record.record_hash != expected_hash:
            findings.append(
                AuditReplayFinding(
                    sequence_number=record.sequence_number, finding="record hash mismatch"
                )
            )
        try:
            key = keyring.key_for(record.key_id)
            expected_signature = sign_payload(
                unsigned | {"record_hash": record.record_hash}, key.secret
            )
            if not hmac.compare_digest(record.signature, expected_signature):
                findings.append(
                    AuditReplayFinding(
                        sequence_number=record.sequence_number,
                        finding="signature mismatch",
                    )
                )
        except ValueError:
            findings.append(
                AuditReplayFinding(sequence_number=record.sequence_number, finding="unknown key")
            )
        expected_previous = record.record_hash
    return AuditReplayReport(
        status=AuditVerificationStatus.TAMPERED if findings else AuditVerificationStatus.VALID,
        checked_records=len(values),
        findings=tuple(findings),
        head_hash=values[-1].record_hash,
    )


def replay_verify_ledger(path: Path, keyring: AuditKeyRing) -> AuditReplayReport:
    return verify_ledger_records(read_jsonl_ledger(path), keyring)


def dialect_for_url(database_url: str) -> AuditStoreDialect:
    if database_url.startswith(("postgresql://", "postgresql+psycopg://")):
        return AuditStoreDialect.POSTGRESQL
    return AuditStoreDialect.SQLITE


def sqlite_path_from_url(database_url: str) -> Path:
    if database_url.startswith("sqlite:///"):
        return Path(database_url.removeprefix("sqlite:///"))
    if database_url.startswith("sqlite://"):
        return Path(database_url.removeprefix("sqlite://"))
    return Path(database_url)


def genesis_hash() -> str:
    return hashlib.sha256(b"agentshield-fw-audit-genesis").hexdigest()


def stable_json_hash(value: dict[str, Any]) -> str:
    payload = json.dumps(value, sort_keys=True, separators=(",", ":"), default=str)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def sign_payload(payload: dict[str, Any], key: str) -> str:
    canonical = json.dumps(payload, sort_keys=True, separators=(",", ":"), default=str).encode(
        "utf-8"
    )
    digest = hmac.new(key.encode("utf-8"), canonical, hashlib.sha256).hexdigest()
    return f"{LEDGER_SIGNATURE_PREFIX}{digest}"
