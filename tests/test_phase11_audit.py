import json
from datetime import UTC, datetime, timedelta
from pathlib import Path

from typer.testing import CliRunner

from agentshield_fw.cli import app
from agentshield_fw.core import (
    POSTGRES_AUDIT_DDL,
    AuditEvent,
    AuditEventStore,
    AuditKeyRing,
    AuditLedger,
    AuditStoreDialect,
    AuditVerificationStatus,
    Decision,
    DecisionRoute,
    ProvenanceGraph,
    RedisAuditQueueFallback,
    export_audit_ledger,
    read_jsonl_ledger,
    replay_verify_ledger,
    sign_audit_payload,
    verify_ledger_records,
)
from agentshield_fw.core.security import local_development_key

NOW = datetime(2026, 6, 11, 12, 0, tzinfo=UTC)


def make_event(index: int = 1, *, risk_score: int = 15) -> AuditEvent:
    payload = {
        "request_id": f"00000000-0000-0000-0000-0000000000{index:02d}",
        "intent_id": f"00000000-0000-0000-0000-0000000001{index:02d}",
        "trace_id": f"00000000-0000-0000-0000-0000000002{index:02d}",
        "user_id": f"user_{index}",
        "tool": "ticketing",
        "action_verb": "comment",
        "resource_id": f"ticket:SEC-{index}",
        "final_decision": "ALLOW",
        "route": "allow",
        "risk_score": risk_score,
        "policy_rule_ids": ["ticketing.allowlist.default"],
        "request_hash": f"{index:064x}",
        "policy_version": "test-policy-v1",
    }
    return AuditEvent(
        request_id=payload["request_id"],
        intent_id=payload["intent_id"],
        trace_id=payload["trace_id"],
        user_id=payload["user_id"],
        tool=payload["tool"],
        action_verb=payload["action_verb"],
        resource_id=payload["resource_id"],
        final_decision=Decision.ALLOW,
        route=DecisionRoute.ALLOW,
        risk_score=risk_score,
        policy_rule_ids=tuple(payload["policy_rule_ids"]),
        model_rationale_summary="Allowed by deterministic low-risk policy.",
        request_hash=payload["request_hash"],
        policy_version=payload["policy_version"],
        signature=sign_audit_payload(payload, "event-key"),
    )


def test_append_only_jsonl_ledger_and_replay_verification(tmp_path: Path) -> None:
    keyring = AuditKeyRing.local_dev("ledger-key")
    ledger_path = tmp_path / "ledger.jsonl"
    ledger = AuditLedger(keyring=keyring, ledger_path=ledger_path)

    first = ledger.append(make_event(1), now=NOW)
    second = ledger.append(make_event(2), now=NOW + timedelta(seconds=1))
    loaded = read_jsonl_ledger(ledger_path)
    report = replay_verify_ledger(ledger_path, keyring)

    assert first.sequence_number == 1
    assert second.sequence_number == 2
    assert second.previous_hash == first.record_hash
    assert len(loaded) == 2
    assert report.status is AuditVerificationStatus.VALID
    assert report.head_hash == second.record_hash


def test_tamper_detection_finds_event_hash_and_signature_mismatch() -> None:
    keyring = AuditKeyRing.local_dev("ledger-key")
    ledger = AuditLedger(keyring=keyring)
    record = ledger.append(make_event(1), now=NOW)
    tampered_event = record.event.model_copy(update={"risk_score": 99})
    tampered_record = record.model_copy(update={"event": tampered_event})

    report = verify_ledger_records((tampered_record,), keyring)

    assert report.status is AuditVerificationStatus.TAMPERED
    assert any("event hash mismatch" in finding.finding for finding in report.findings)


def test_sqlite_event_store_persists_and_fetches_records(tmp_path: Path) -> None:
    keyring = AuditKeyRing.local_dev("ledger-key")
    ledger = AuditLedger(keyring=keyring)
    record = ledger.append(make_event(1), now=NOW)
    store = AuditEventStore(f"sqlite:///{tmp_path / 'audit.db'}")

    store.initialize()
    store.append(record)
    fetched = store.fetch_all()

    assert store.dialect is AuditStoreDialect.SQLITE
    assert len(fetched) == 1
    assert fetched[0].record_hash == record.record_hash
    assert verify_ledger_records(fetched, keyring).valid is True


def test_postgresql_store_path_is_recognized_without_network_connection() -> None:
    store = AuditEventStore(
        "postgresql://audit:secret@localhost:5432/agentshield",
        offline=True,
    )

    store.initialize()

    assert store.dialect is AuditStoreDialect.POSTGRESQL
    assert "JSONB" in POSTGRES_AUDIT_DDL
    assert store.fetch_all() == ()


def test_redis_queue_fallback_enforces_rate_limit() -> None:
    keyring = AuditKeyRing.local_dev("ledger-key")
    ledger = AuditLedger(keyring=keyring)
    queue = RedisAuditQueueFallback(max_events_per_window=1)

    accepted = queue.enqueue(ledger.append(make_event(1), now=NOW))
    rejected = queue.enqueue(ledger.append(make_event(1), now=NOW))
    queued_before_drain = queue.size()
    drained = queue.dequeue_all()

    assert accepted is True
    assert rejected is False
    assert queued_before_drain == 1
    assert len(drained) == 1
    assert queue.size() == 0


def test_key_rotation_preserves_verifiability_across_records() -> None:
    keyring = AuditKeyRing.local_dev("old-ledger-key")
    ledger = AuditLedger(keyring=keyring)
    first = ledger.append(make_event(1), now=NOW)
    rotated = keyring.rotate(
        "local-dev-v2",
        "new-ledger-key",
        now=NOW + timedelta(minutes=1),
    )
    ledger.keyring = rotated
    second = ledger.append(make_event(2), now=NOW + timedelta(minutes=2))

    report = ledger.verify()

    assert first.key_id == "local-dev-v1"
    assert second.key_id == "local-dev-v2"
    assert report.valid is True


def test_provenance_graph_and_export_include_decision_lineage(tmp_path: Path) -> None:
    keyring = AuditKeyRing.local_dev("ledger-key")
    ledger = AuditLedger(keyring=keyring)
    record = ledger.append(make_event(1), now=NOW)
    export_path = tmp_path / "exports" / "audit.json"

    graph = ProvenanceGraph.from_audit_event(record.event)
    exported = export_audit_ledger(ledger.records, export_path)
    payload = json.loads(export_path.read_text(encoding="utf-8"))

    assert {node.node_type for node in graph.nodes} == {
        "request",
        "intent",
        "decision_trace",
        "audit_event",
    }
    assert tuple(edge.relation for edge in graph.edges) == (
        "derived_intent",
        "evaluated_by",
        "recorded_as",
    )
    assert exported.record_count == 1
    assert payload["record_count"] == 1
    assert payload["records"][0]["provenance"]["nodes"]


def test_cli_audit_verify_writes_report(tmp_path: Path) -> None:
    keyring = AuditKeyRing.local_dev(local_development_key("audit"))
    ledger_path = tmp_path / "ledger.jsonl"
    output_path = tmp_path / "report.json"
    ledger = AuditLedger(keyring=keyring, ledger_path=ledger_path)
    ledger.append(make_event(1), now=NOW)

    result = CliRunner().invoke(
        app,
        [
            "audit-verify",
            "--ledger-path",
            str(ledger_path),
            "--output",
            str(output_path),
        ],
    )

    assert result.exit_code == 0
    assert "valid" in result.output
    assert json.loads(output_path.read_text(encoding="utf-8"))["status"] == "valid"
