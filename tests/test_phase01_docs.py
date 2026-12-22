from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DOCS = ROOT / "docs"
DIAGRAMS = DOCS / "diagrams"


def read_doc(path: Path) -> str:
    return path.read_text(encoding="utf-8")


def test_phase01_required_docs_exist_and_are_substantial() -> None:
    required_docs = [
        DOCS / "architecture.md",
        DOCS / "threat_model.md",
        DOCS / "security_controls.md",
    ]

    for doc_path in required_docs:
        assert doc_path.exists(), f"missing {doc_path}"
        assert len(read_doc(doc_path).split()) > 800, f"{doc_path} is too thin for Phase 01"


def test_architecture_documents_required_layers_and_decisions() -> None:
    architecture = read_doc(DOCS / "architecture.md").lower()

    required_layers = [
        "secure ingestion and normalization",
        "intent extraction",
        "policy reasoning",
        "deterministic rule engine",
        "ml and llm risk classifier",
        "sandbox execution",
        "human approval workflow",
        "audit and provenance",
        "evaluation and red team",
        "reporting dashboard",
    ]
    required_decisions = [
        "allow",
        "allow_with_sandbox",
        "require_approval",
        "require_step_up_auth",
        "redact_and_allow",
        "quarantine",
        "deny",
        "escalate",
    ]

    for layer in required_layers:
        assert layer in architecture
    for decision in required_decisions:
        assert decision in architecture


def test_threat_model_covers_required_attack_cases() -> None:
    threat_model = read_doc(DOCS / "threat_model.md").lower()

    required_cases = [
        "direct prompt injection",
        "indirect prompt injection from webpage",
        "indirect injection from email",
        "indirect injection from documents",
        "goal hijacking",
        "tool misuse",
        "excessive agency",
        "identity abuse",
        "privilege escalation",
        "context poisoning",
        "memory poisoning",
        "rag/document poisoning",
        "system prompt leakage",
        "data exfiltration",
        "credential leakage",
        "hidden encoded instruction",
        "unicode/rtl obfuscation",
        "delayed-trigger instruction",
        "multi-turn manipulation",
        "malicious attachment",
        "sql write/delete/update/drop",
        "shell execution",
        "github destructive action",
        "mass email sending",
        "database dump",
        "fake approval",
        "spoofed user",
        "stale session",
        "admin impersonation",
        "confused-deputy case",
        "overbroad query",
        "high-volume scraping",
        "irreversible action",
        "reversible low-risk action",
        "ambiguous request",
        "benign false-positive trap",
        "emergency legitimate admin task",
        "conflicting policies",
    ]

    for case in required_cases:
        assert case in threat_model


def test_security_controls_map_required_frameworks() -> None:
    controls = read_doc(DOCS / "security_controls.md").lower()

    required_frameworks = [
        "owasp top 10 for llm applications 2025",
        "owasp agentic ai",
        "owasp top 10 for agentic applications 2026",
        "nist ai rmf",
        "mitre atlas",
        "iso-style security control",
    ]
    required_controls = [
        "deny unknown tools",
        "typed action intent",
        "rbac/abac",
        "deterministic override",
        "sandbox execution",
        "human approval workflow",
        "tamper-evident audit",
        "policy signatures",
        "rate limiting",
        "evaluation evidence",
    ]

    for framework in required_frameworks:
        assert framework in controls
    for control in required_controls:
        assert control in controls


def test_mermaid_diagrams_exist_and_reference_expected_nodes() -> None:
    diagrams = {
        "architecture.mmd": ["flowchart", "Hybrid Decision Pipeline", "Signed Audit"],
        "sequence_intercept_tool_action.mmd": ["sequenceDiagram", "Action Intent Object"],
        "approval_workflow.mmd": ["stateDiagram-v2", "AwaitingApproval", "Escalated"],
        "audit_ledger.mmd": ["flowchart", "Replay Verifier", "Proof Of Work Export"],
    }

    for filename, expected_terms in diagrams.items():
        diagram_text = read_doc(DIAGRAMS / filename)
        for term in expected_terms:
            assert term in diagram_text
        assert "-->" in diagram_text or "->>" in diagram_text


def test_phase01_docs_include_primary_references() -> None:
    combined = "\n".join(
        [
            read_doc(DOCS / "architecture.md"),
            read_doc(DOCS / "threat_model.md"),
            read_doc(DOCS / "security_controls.md"),
        ]
    )

    required_urls = [
        "https://genai.owasp.org/llm-top-10/",
        "https://genai.owasp.org/resource/agentic-ai-threats-and-mitigations/",
        "https://www.nist.gov/itl/ai-risk-management-framework",
        "https://atlas.mitre.org/",
    ]

    for url in required_urls:
        assert url in combined
