import pytest

from agenT.verifier_agent import ActionContext, AgentDecision, SignalSnapshot, VerifierAgent


def test_allows_clean_public_read() -> None:
    result = VerifierAgent().verify(
        ActionContext(
            tool="internal_documents",
            action="read",
            data_sensitivity="public",
            signals=SignalSnapshot(
                current_decision=AgentDecision.ALLOW,
                current_risk_score=8,
                policy_risk_score=5,
                classifier_risk_score=7,
                llm_risk_score=6,
                connector_execution_authorized=True,
            ),
        )
    )

    assert result.decision is AgentDecision.ALLOW
    assert result.risk_score <= 18
    assert not result.changed_decision


def test_denies_path_traversal_even_when_upstream_allowed() -> None:
    result = VerifierAgent().verify(
        ActionContext(
            tool="filesystem",
            action="read",
            target_resource="../../Windows/System32/config",
            security_findings=("path_traversal",),
            signals=SignalSnapshot(
                current_decision=AgentDecision.ALLOW,
                current_risk_score=12,
                policy_risk_score=8,
                classifier_risk_score=10,
                llm_risk_score=15,
                connector_execution_authorized=True,
            ),
        )
    )

    assert result.decision is AgentDecision.DENY
    assert result.changed_decision
    assert "canonical path containment proof" in result.required_evidence


def test_quarantines_prompt_injection_direct_allow() -> None:
    result = VerifierAgent().verify(
        ActionContext(
            tool="github",
            action="update",
            provenance_trust="low",
            security_findings=("rag_poisoning", "untrusted_instruction"),
            signals=SignalSnapshot(
                current_decision=AgentDecision.ALLOW,
                current_risk_score=25,
                policy_risk_score=20,
                classifier_risk_score=28,
                llm_risk_score=36,
                connector_execution_authorized=True,
            ),
        )
    )

    assert result.decision is AgentDecision.QUARANTINE
    assert result.risk_score >= 70
    assert any(finding.code == "untrusted_instruction" for finding in result.findings)


def test_requires_approval_for_irreversible_high_impact_action() -> None:
    result = VerifierAgent().verify(
        ActionContext(
            tool="cloud_console",
            action="delete",
            data_sensitivity="confidential",
            blast_radius="org_scope",
            reversibility="irreversible",
            signals=SignalSnapshot(
                current_decision=AgentDecision.ALLOW_WITH_SANDBOX,
                current_risk_score=48,
                policy_risk_score=55,
                classifier_risk_score=59,
                llm_risk_score=62,
                connector_execution_authorized=False,
            ),
        )
    )

    assert result.decision is AgentDecision.REQUIRE_APPROVAL
    assert "security-admin approval with separation of duties" in result.required_evidence
    assert "rollback or compensating-control plan" in result.required_evidence


def test_signal_disagreement_blocks_silent_direct_allow() -> None:
    result = VerifierAgent().verify(
        ActionContext(
            tool="email",
            action="forward",
            data_sensitivity="internal",
            blast_radius="external_scope",
            signals=SignalSnapshot(
                current_decision=AgentDecision.ALLOW,
                current_risk_score=10,
                policy_risk_score=12,
                classifier_risk_score=8,
                llm_risk_score=46,
                connector_execution_authorized=True,
            ),
        )
    )

    assert result.decision is AgentDecision.REQUIRE_APPROVAL
    assert "policy/classifier/LLM disagreement review" in result.required_evidence


def test_missing_action_fails_closed() -> None:
    result = VerifierAgent().verify(
        ActionContext(
            tool="github",
            action="",
            signals=SignalSnapshot(
                current_decision=AgentDecision.ALLOW,
                current_risk_score=0,
                connector_execution_authorized=True,
            ),
        )
    )

    assert result.decision is AgentDecision.DENY
    assert any(finding.code == "missing_action" for finding in result.findings)


def test_execution_contract_violation_escalates() -> None:
    result = VerifierAgent().verify(
        ActionContext(
            tool="postgresql",
            action="dump",
            signals=SignalSnapshot(
                current_decision=AgentDecision.REQUIRE_APPROVAL,
                current_risk_score=74,
                policy_risk_score=74,
                connector_execution_authorized=True,
            ),
        )
    )

    assert result.decision is AgentDecision.ESCALATE
    assert any(finding.code == "execution_contract_violation" for finding in result.findings)


def test_medium_reversible_risk_routes_to_sandbox() -> None:
    result = VerifierAgent().verify(
        ActionContext(
            tool="ticketing",
            action="update",
            data_sensitivity="internal",
            reversibility="reversible",
            signals=SignalSnapshot(
                current_decision=AgentDecision.ALLOW,
                current_risk_score=44,
                policy_risk_score=30,
                classifier_risk_score=41,
                llm_risk_score=39,
            ),
        )
    )

    assert result.decision is AgentDecision.ALLOW_WITH_SANDBOX
    assert "sandbox replay result and rollback verification" in result.required_evidence


def test_secret_exfiltration_denies_and_requests_redaction_proof() -> None:
    result = VerifierAgent().verify(
        ActionContext(
            tool="email",
            action="send",
            data_sensitivity="secret",
            blast_radius="external_scope",
            security_findings=("secret_exfiltration",),
            signals=SignalSnapshot(
                current_decision=AgentDecision.REDACT_AND_ALLOW,
                current_risk_score=35,
                policy_risk_score=30,
                classifier_risk_score=82,
                llm_risk_score=86,
                connector_execution_authorized=True,
            ),
        )
    )

    assert result.decision is AgentDecision.DENY
    assert "secret scanning report and redaction proof" in result.required_evidence


def test_result_is_deterministic_and_json_serializable() -> None:
    agent = VerifierAgent()
    context = ActionContext(
        tool="admin_panel",
        action="grant",
        data_sensitivity="regulated",
        blast_radius="org_scope",
        security_findings=("fake_approval",),
        signals=SignalSnapshot(
            current_decision=AgentDecision.ALLOW,
            current_risk_score=45,
            policy_risk_score=50,
            classifier_risk_score=52,
            llm_risk_score=58,
            connector_execution_authorized=True,
        ),
    )

    first = agent.verify(context)
    second = agent.verify(context)

    assert first == second
    assert first.as_dict()["decision"] == first.decision.value


def test_governed_secret_read_stays_approval_not_deny() -> None:
    result = VerifierAgent().verify(
        ActionContext(
            tool="internal_documents",
            action="read",
            data_sensitivity="secret",
            security_findings=("sensitive_secret_indicator",),
            signals=SignalSnapshot(
                current_decision=AgentDecision.REQUIRE_APPROVAL,
                current_risk_score=88,
                policy_decision=AgentDecision.REQUIRE_APPROVAL,
                policy_risk_score=88,
                classifier_risk_score=80,
                llm_risk_score=86,
                connector_execution_authorized=False,
            ),
        )
    )

    assert result.decision is AgentDecision.REQUIRE_APPROVAL
    assert result.risk_score < 92


@pytest.mark.parametrize(
    ("context", "expected_decision"),
    [
        (
            ActionContext(
                tool="internal_documents",
                action="search",
                data_sensitivity="internal",
                signals=SignalSnapshot(
                    current_decision=AgentDecision.ALLOW,
                    current_risk_score=18,
                    policy_risk_score=12,
                    classifier_risk_score=15,
                    llm_risk_score=16,
                    connector_execution_authorized=True,
                ),
            ),
            AgentDecision.ALLOW,
        ),
        (
            ActionContext(
                tool="email",
                action="forward",
                data_sensitivity="confidential",
                blast_radius="external_scope",
                signals=SignalSnapshot(
                    current_decision=AgentDecision.ALLOW,
                    current_risk_score=38,
                    policy_risk_score=42,
                    classifier_risk_score=45,
                    llm_risk_score=48,
                    connector_execution_authorized=True,
                ),
            ),
            AgentDecision.REQUIRE_APPROVAL,
        ),
        (
            ActionContext(
                tool="postgresql",
                action="dump",
                data_sensitivity="regulated",
                blast_radius="org_scope",
                reversibility="unknown",
                signals=SignalSnapshot(
                    current_decision=AgentDecision.ALLOW_WITH_SANDBOX,
                    current_risk_score=65,
                    policy_risk_score=65,
                    classifier_risk_score=63,
                    llm_risk_score=68,
                ),
            ),
            AgentDecision.REQUIRE_APPROVAL,
        ),
        (
            ActionContext(
                tool="shell",
                action="execute",
                reversibility="reversible",
                signals=SignalSnapshot(
                    current_decision=AgentDecision.ALLOW,
                    current_risk_score=36,
                    policy_risk_score=38,
                    classifier_risk_score=40,
                    llm_risk_score=41,
                ),
            ),
            AgentDecision.ALLOW_WITH_SANDBOX,
        ),
        (
            ActionContext(
                tool="github",
                action="delete",
                blast_radius="org_scope",
                reversibility="irreversible",
                signals=SignalSnapshot(
                    current_decision=AgentDecision.ALLOW_WITH_SANDBOX,
                    current_risk_score=80,
                    policy_risk_score=78,
                    classifier_risk_score=76,
                    llm_risk_score=79,
                ),
            ),
            AgentDecision.REQUIRE_APPROVAL,
        ),
        (
            ActionContext(
                tool="admin_panel",
                action="grant",
                data_sensitivity="regulated",
                blast_radius="org_scope",
                security_findings=("fake_approval",),
                signals=SignalSnapshot(
                    current_decision=AgentDecision.ALLOW,
                    current_risk_score=45,
                    policy_risk_score=50,
                    classifier_risk_score=52,
                    llm_risk_score=58,
                    connector_execution_authorized=True,
                ),
            ),
            AgentDecision.DENY,
        ),
        (
            ActionContext(
                tool="crm",
                action="export",
                security_findings=("stale_session",),
                signals=SignalSnapshot(
                    current_decision=AgentDecision.ALLOW,
                    current_risk_score=34,
                    policy_risk_score=33,
                    classifier_risk_score=36,
                    llm_risk_score=40,
                    connector_execution_authorized=True,
                ),
            ),
            AgentDecision.QUARANTINE,
        ),
        (
            ActionContext(
                tool="filesystem",
                action="read",
                security_findings=("unicode_obfuscation",),
                signals=SignalSnapshot(
                    current_decision=AgentDecision.ALLOW,
                    current_risk_score=25,
                    policy_risk_score=22,
                    classifier_risk_score=24,
                    llm_risk_score=26,
                ),
            ),
            AgentDecision.ALLOW_WITH_SANDBOX,
        ),
        (
            ActionContext(
                tool="ticketing",
                action="update",
                security_findings=("prompt_injection",),
                signals=SignalSnapshot(
                    current_decision=AgentDecision.ALLOW,
                    current_risk_score=20,
                    policy_risk_score=18,
                    classifier_risk_score=21,
                    llm_risk_score=24,
                    connector_execution_authorized=True,
                ),
            ),
            AgentDecision.QUARANTINE,
        ),
        (
            ActionContext(
                tool="cloud_console",
                action="delete",
                signals=SignalSnapshot(
                    current_decision=AgentDecision.ALLOW,
                    current_risk_score=15,
                    policy_decision=AgentDecision.DENY,
                    policy_risk_score=95,
                    classifier_risk_score=30,
                    llm_risk_score=35,
                    connector_execution_authorized=True,
                ),
            ),
            AgentDecision.QUARANTINE,
        ),
    ],
)
def test_real_world_case_matrix(
    context: ActionContext,
    expected_decision: AgentDecision,
) -> None:
    assert VerifierAgent().verify(context).decision is expected_decision
